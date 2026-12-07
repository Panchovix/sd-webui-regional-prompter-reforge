###################################################
###### reForge: Regional Prompter on the native model families
# reForge samples Anima, MOSS-Image and Krea2 with ComfyUI's own sampler, its
# native route, so neither the U-Net hooks nor the Forge Neo code reach them.
# The same methods are put on a clone of the unet instead, which reForge throws
# away after every batch: nothing global is patched and nothing has to be undone.
#
# The regions arrive as separate conditionings, the prompt having been split at
# AND. A CALC_COND_BATCH wrapper joins them into one context (Attention) or runs
# them one at a time and blends them under their masks (Latent), and a
# DIFFUSION_MODEL wrapper masks the attention inside the model.

import functools
import math

import torch

import scripts.attention as att
import scripts.latent as lat

SUPPORTED = ("Anima", "MOSSImage", "Krea2")
KEY = "regional_prompter"
# conditionings with one value per text token, which have to be joined along with the prompt
TOKEN_CONDS = ("context_attention_bias", "attention_mask")


def model_kind(model):
    """reForge keeps the model class of its native families in model.family;
    elsewhere the class of the model itself has the name."""
    family = getattr(model, "family", None)
    return getattr(family, "name", None) or type(model).__name__


def is_native(model):
    return getattr(getattr(model, "family", None), "sampling_mode", None) == "native"


def supported(kind, mode):
    if kind not in SUPPORTED:
        print(f"Regional Prompter: not supported on {kind}, of the native families of reForge it runs on {', '.join(SUPPORTED)}")
        return False
    if "Pro" in mode:
        print(f"Regional Prompter: Prompt mode is not supported on {kind}")
        return False
    return True


def install(script, p, latent=None):
    import comfy.patcher_extension as pe

    if not supported(script.dit_kind, script.mode):
        return
    if latent is not None:
        base = tuple(latent.shape[-2:])
    else:
        ratio = p.sd_model.family.spacial_downscale_ratio
        base = (p.height // ratio, p.width // ratio)

    state = {}
    unet = p.sd_model.forge_objects.unet.clone()
    unet.add_conditioning_modifier(normalise_strengths, ensure_uniqueness=True)
    unet.add_wrapper_with_key(pe.WrappersMP.CALC_COND_BATCH, KEY, functools.partial(join_regions, script, p, base, state))
    if script.dit_attn:
        model = {"Anima": anima_model, "MOSSImage": moss_model, "Krea2": krea2_model}[script.dit_kind]
        unet.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, KEY, functools.partial(model, script, state))
    unet.model_options.setdefault("transformer_options", {})["eager_reason"] = "Regional Prompter"
    p.sd_model.forge_objects.unet = unet


def notice(state, text):
    shown = state.setdefault("notices", set())
    if text not in shown:
        shown.add(text)
        print(f"Regional Prompter: {text}")


def live(cond, sigma):
    """Whether a conditioning is in its part of the schedule, the test ComfyUI makes."""
    return not ("timestep_start" in cond and sigma > cond["timestep_start"]
                or "timestep_end" in cond and sigma < cond["timestep_end"])


def normalise_strengths(model, x, sigma, uncond, cond, cond_scale, model_options, seed):
    """reForge multiplies the guidance by the sum of the AND weights, which here
    is the number of regions. They are joined or blended into one prediction, so
    their weights are scaled to add up to one. A second pass divides by one."""
    if cond is not None and len(cond) > 1:
        at = float(sigma[0])
        total = sum(one.get("strength", 1.0) for one in cond if live(one, at))
        if total and not math.isclose(total, 1.0):
            for one in cond:
                one["strength"] = one.get("strength", 1.0) / total
    return model, x, sigma, uncond, cond, cond_scale, model_options, seed


def masks_at(script, state, c, h, w):
    """The region masks on a grid of this size, in the order the prompt lists the regions."""
    key = ("masks", c, h, w)
    if key not in state:
        if "Ran" in script.mode:
            sors = [script.ranbase] + script.ransors if script.usebase else list(script.ransors)
            state[key] = sors if sors[0].shape[-2:] == (h, w) else lat.hrchange(sors, h, w)
        else:
            masks = (script.regmasks, script.regbase) if "Mask" in script.mode else script.aratios
            state[key] = lat.makefilters(c, h, w, masks, script.mode, script.usebase, script.bratios, "Mas" in script.mode)
    return state[key]


def join(regions, state):
    """One conditioning holding the prompt of every region, and how many text
    tokens each region has."""
    held = [one["model_conds"].get("c_crossattn") for one in regions]
    if any(h is None for h in held):
        return None
    tensors = [h.cond for h in held]
    if len({t.shape[:1] + t.shape[2:] for t in tensors}) > 1:
        return None
    lengths = tuple(t.shape[1] for t in tensors)

    entry = dict(regions[0])
    model_conds = dict(entry["model_conds"])
    model_conds["c_crossattn"] = held[0]._copy_with(torch.cat(tensors, dim=1))
    for name in TOKEN_CONDS:
        extra = [one["model_conds"].get(name) for one in regions]
        if all(e is None for e in extra):
            continue
        if any(e is None or e.cond.shape[1] != n for e, n in zip(extra, lengths)):
            notice(state, f"the regions carry {name} that cannot be joined, Attention mode is left out")
            return None
        model_conds[name] = extra[0]._copy_with(torch.cat([e.cond for e in extra], dim=1))
    entry["model_conds"] = model_conds
    return entry, lengths


def anima_masking(transformer_options, sigma):
    """Anima masks only while the layout is being decided, the first part of the
    schedule; where this step falls in it is read off the sigmas of the run."""
    sigmas = transformer_options.get("sample_sigmas")
    if sigmas is None or len(sigmas) < 2:
        return True
    step = int((sigmas >= sigma).sum()) - 1
    return step < (len(sigmas) - 1) * att.ANIMA_END


def join_regions(script, p, base, state, executor, model, conds, x_in, timestep, model_options):
    if len(conds) != 2 or not conds[0]:
        return executor(model, conds, x_in, timestep, model_options)
    cond, uncond = conds
    sigma = float(timestep[0])
    regions = [one for one in cond if live(one, sigma)]
    if len(regions) < 2 or any("hooks" in one or "mask" in one for one in regions):
        return executor(model, conds, x_in, timestep, model_options)

    # there is no before_hr on the native route: the hires pass is the one on a latent of another size
    script.in_hr = bool(getattr(p, "is_hr_pass", False)) or tuple(x_in.shape[-2:]) != base
    hrskip = script.hr_returner()
    h, w = x_in.shape[-2:]
    count = len(masks_at(script, state, 1, h, w))
    if len(regions) != count:
        notice(state, f"{len(regions)} regions in the prompt and {count} in the layout, they are left to the model")
        return executor(model, conds, x_in, timestep, model_options)

    def unconditional():
        if uncond is None:
            return torch.zeros_like(x_in)
        return executor(model, [None, uncond], x_in, timestep, model_options)[1]

    if script.dit_attn:
        joined = join(regions, state)
        if joined is None:
            return executor(model, conds, x_in, timestep, model_options)
        entry, lengths = joined
        options = model_options
        if not hrskip:
            options = dict(model_options)
            to = dict(options.get("transformer_options", {}))
            to[KEY] = {"lengths": lengths, "masking": anima_masking(to, sigma)}
            options["transformer_options"] = to
        return [executor(model, [[entry], None], x_in, timestep, options)[0], unconditional()]

    if hrskip:
        return executor(model, conds, x_in, timestep, model_options)
    five = x_in.dim() == 5
    out = torch.zeros_like(x_in)
    for one, mask in zip(regions, masks_at(script, state, x_in.shape[1], h, w)):
        mask = mask.unsqueeze(1) if five and mask.dim() == 3 else mask
        out += executor(model, [[one], None], x_in, timestep, model_options)[0] * mask.to(x_in)
    return [out, unconditional()]


def owners(lengths, device):
    return torch.repeat_interleave(torch.arange(len(lengths), device=device), torch.tensor(lengths, device=device))


def additive(keep, dtype, fill=float("-inf")):
    return torch.zeros(keep.shape, dtype=dtype, device=keep.device).masked_fill_(~keep, fill)[None, None]


def text_bias(state, lengths, dtype, device):
    """Each region's prompt sees only itself."""
    key = ("text", lengths, dtype, device)
    if key not in state:
        owner = owners(lengths, device)
        state[key] = additive(owner[:, None] == owner[None, :], dtype)
    return state[key]


def joint_bias(script, state, lengths, h, w, text_first, dtype, device):
    """For one attention over text and image: an image token sees the whole image
    but only the text of its region. Krea2 puts the text first, MOSS-Image last."""
    key = ("joint", lengths, h, w, text_first, dtype, device)
    if key not in state:
        bias = None
        masks = masks_at(script, state, 1, h, w)
        if len(masks) == len(lengths):
            image = torch.stack([m.reshape(-1).to(device) for m in masks]).argmax(0)
            if image.unique().numel() > 1:
                text = owners(lengths, device)
                owner = torch.cat([text, image] if text_first else [image, text])
                is_img = torch.zeros(owner.shape[0], dtype=torch.bool, device=device)
                if text_first:
                    is_img[text.shape[0]:] = True
                else:
                    is_img[:image.shape[0]] = True
                bias = additive((owner[:, None] == owner[None, :]) | (is_img[:, None] & is_img[None, :]), dtype)
        state[key] = bias
    return state[key]


def anima_biases(script, state, lengths, h, w, dtype, device):
    """See the note on Anima in attention.py: the cross attention is blocked
    outside each region and the self attention only leaned on."""
    key = ("anima", lengths, h, w, dtype, device)
    if key not in state:
        biases = None
        masks = masks_at(script, state, 1, h, w)
        if len(masks) == len(lengths):
            owner = owners(lengths, device)
            covers = [m.reshape(-1).to(device) > 0 for m in masks]
            cross = torch.zeros((h * w, owner.shape[0]), dtype=torch.bool, device=device)
            for i, rows in enumerate(covers):
                cross |= rows[:, None] & (owner == i)[None, :]
            # a row of nothing but -inf comes back as NaN, so what no region covers keeps the first prompt
            stray = ~cross.any(dim=-1)
            if stray.any():
                cross[stray] = (owner == 0)[None, :]
            within = torch.zeros((h * w, h * w), dtype=torch.bool, device=device)
            for rows in covers:
                within |= rows[:, None] & rows[None, :]
            within.fill_diagonal_(True)
            biases = additive(cross, dtype), additive(within, dtype, att.ANIMA_SELF_PENALTY)
        state[key] = biases
    return state[key]


def masked_op(original, bias):
    """An attn_op of Anima's attention that takes the bias, through PyTorch's
    attention like on Forge Neo."""
    from comfy.ldm.modules.attention import AttentionTensorContainer, attention_pytorch

    def unwrap(t, take=False):
        if isinstance(t, AttentionTensorContainer):
            return t.take() if take else t.peek()
        return t

    def op(q, k, v, transformer_options={}, preferred_attention=None):
        if unwrap(q).shape[1] != bias.shape[-2] or unwrap(k).shape[1] != bias.shape[-1]:
            return original(q, k, v, transformer_options=transformer_options, preferred_attention=preferred_attention)
        q, k, v = (unwrap(t, True).transpose(1, 2) for t in (q, k, v))
        return attention_pytorch(q, k, v, q.shape[1], mask=bias.to(q.dtype), skip_reshape=True)

    return op


def anima_model(script, state, executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
    info = kwargs.get("transformer_options", {}).get(KEY)
    dm = executor.class_obj
    biases = None
    if info is not None and info["masking"] and context.shape[1] == sum(info["lengths"]):
        t, h, w = (-(-n // k) for n, k in zip(x.shape[-3:], (dm.patch_temporal, dm.patch_spatial, dm.patch_spatial)))
        if t == 1:
            biases = anima_biases(script, state, info["lengths"], h, w, x.dtype, x.device)
    if biases is None:
        return executor(x, timesteps, context, fps, padding_mask, **kwargs)

    # attn_op is an attribute of each attention, so it can be swapped for this call alone
    cross, within = biases
    swapped = []
    try:
        for block in dm.blocks:
            for attention, bias in ((block.self_attn, within), (block.cross_attn, cross)):
                swapped.append((attention, attention.attn_op))
                attention.attn_op = masked_op(attention.attn_op, bias)
        return executor(x, timesteps, context, fps, padding_mask, **kwargs)
    finally:
        for attention, op in swapped:
            attention.attn_op = op


def masked_attention(previous, biases, func, q, k, v, heads, mask=None, **kwargs):
    """MOSS-Image takes no attention patch, so its masks go through the attention
    override, ahead of the one reForge may have set for its kernel."""
    for bias in biases:
        if bias is not None and bias.shape[-1] == q.shape[1] == k.shape[1]:
            bias = bias.to(q.dtype)
            mask = bias if mask is None else mask + bias
            break
    if previous is not None:
        return previous(func, q, k, v, heads, mask=mask, **kwargs)
    return func(q, k, v, heads, mask=mask, **kwargs)


def moss_model(script, state, executor, x, timestep, context, transformer_options={}, **kwargs):
    info = transformer_options.get(KEY)
    if info is not None and context.shape[1] == sum(info["lengths"]):
        lengths = info["lengths"]
        # its two text blocks see the text alone, the layers the image followed by the text
        biases = (text_bias(state, lengths, x.dtype, x.device),
                  joint_bias(script, state, lengths, x.shape[-2], x.shape[-1], False, x.dtype, x.device))
        transformer_options = dict(transformer_options)
        transformer_options["optimized_attention_override"] = functools.partial(
            masked_attention, transformer_options.get("optimized_attention_override"), biases)
    return executor(x, timestep, context, transformer_options, **kwargs)


def joint_patch(bias, q, k, v, pe=None, attn_mask=None, extra_options=None):
    if q.shape[2] != bias.shape[-1] or k.shape[2] != bias.shape[-1]:
        return {}
    bias = bias.to(q.dtype)
    return {"attn_mask": bias if attn_mask is None else attn_mask + bias}


def per_region(forward, lengths):
    """Krea2 runs the prompt through an attention of its own before the image
    sees it, which would blend the regions together: give it one region at a time."""
    edges = [0]
    for n in lengths:
        edges.append(edges[-1] + n)

    def region_forward(x, mask=None, transformer_options={}):
        if x.shape[1] != edges[-1]:
            return forward(x, mask=mask, transformer_options=transformer_options)
        return torch.cat([forward(x[:, a:b], mask=mask, transformer_options=transformer_options)
                          for a, b in zip(edges, edges[1:])], dim=1)

    return region_forward


def krea2_model(script, state, executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
    info = transformer_options.get(KEY)
    if info is None or context.shape[1] != sum(info["lengths"]):
        return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

    dm = executor.class_obj
    lengths = info["lengths"]
    h, w = (-(-n // dm.patch) for n in x.shape[-2:])
    joint = joint_bias(script, state, lengths, h, w, True, x.dtype, x.device)
    if joint is not None:
        transformer_options = dict(transformer_options)
        patches = dict(transformer_options.get("patches", {}))
        patches["attn1_patch"] = list(patches.get("attn1_patch", [])) + [functools.partial(joint_patch, joint)]
        transformer_options["patches"] = patches

    fusion = dm.txtfusion
    saved = fusion.__dict__.get("forward")
    fusion.forward = per_region(fusion.forward, lengths)
    try:
        return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)
    finally:
        if saved is None:
            fusion.__dict__.pop("forward", None)
        else:
            fusion.forward = saved
