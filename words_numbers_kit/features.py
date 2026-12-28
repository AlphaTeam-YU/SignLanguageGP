import numpy as np

# 4) الفيتشرز والـ augmentation
BODY = [0, 11, 12, 13, 14, 15, 16]                     # أنف، أكتاف، كوع، رسغ
FACE = list(range(0, 20, 2)) + list(range(32, 40))     # شفايف + حواجب (18 نقطة)
PARENT = np.array([0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19])  # أب النقاط 1..20
FACE_MIRROR = np.arange(40)
for a, b in [(0,6),(1,5),(2,4),(7,11),(8,10),(12,16),(13,15),(17,19),
             (20,29),(21,28),(22,27),(23,26),(24,31),(25,30),(32,36),(33,37),(34,38),(35,39)]:
    FACE_MIRROR[a], FACE_MIRROR[b] = b, a

def split_parts(x, aspect):
    B, T = x.shape[:2]
    pose = x[..., :132].reshape(B, T, 33, 4)[..., :3].copy()
    face = x[..., 132:252].reshape(B, T, 40, 3).copy()
    lh = x[..., 252:315].reshape(B, T, 21, 3).copy()
    rh = x[..., 315:378].reshape(B, T, 21, 3).copy()
    for a in (pose, face, lh, rh):
        a[..., 1] *= aspect          # إحداثيات MediaPipe مقسومة على العرض والطول كل لحاله
    return pose, face, lh, rh

def present(a):
    return np.any(a != 0, axis=(-1, -2))                # (B, T)

def fill_time(a, ok):
    """الفريم الناقص ياخذ أقرب فريم موجود. a: (B,T,K,C)  ok: (B,T)"""
    T = ok.shape[1]; t = np.arange(T)
    dist = np.where(ok[:, None, :], np.abs(t[:, None] - t[None, :])[None], 10**6)
    src = dist.argmin(-1)
    return a[np.arange(len(a))[:, None], src]

def rot_scale(rng, B, max_deg, lo, hi, shear=0.0):
    th = np.deg2rad(rng.uniform(-max_deg, max_deg, B))
    R = np.stack([np.cos(th), -np.sin(th), np.sin(th), np.cos(th)], -1).reshape(B, 2, 2)
    S = np.zeros((B, 2, 2)); S[:, 0, 0] = rng.uniform(lo, hi, B); S[:, 1, 1] = rng.uniform(lo, hi, B)
    S[:, 0, 1] = rng.uniform(-shear, shear, B)
    return (R @ S).astype(np.float32)

def apply(a, M, center=0.0):
    """تحويل x,y للنقاط الموجودة فقط (الأصفار بتضل أصفار)."""
    ok = np.any(a != 0, axis=-1, keepdims=True)
    out = a.copy()
    out[..., :2] = np.einsum('btkc,bdc->btkd', a[..., :2] - center, M) + center
    return np.where(ok, out, 0.0)

def time_warp(rng, parts):
    """قص بسيط وتسريع/تبطيء، مع interpolation بين الفريمات."""
    B, T = parts[0].shape[:2]
    a = rng.uniform(0, 0.08, (B, 1)); b = rng.uniform(0.92, 1.0, (B, 1))
    u = np.linspace(0, 1, T)[None] ** np.exp(rng.uniform(-0.25, 0.25, (B, 1)))
    pos = (a + (b - a) * u) * (T - 1)
    pos = np.clip(pos + rng.uniform(-0.3, 0.3, pos.shape), 0, T - 1)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, T - 1); w = (pos - i0)[..., None, None]
    bi = np.arange(B)[:, None]
    out = []
    for p in parts:
        p0, p1 = p[bi, i0], p[bi, i1]
        both = (np.any(p0 != 0, axis=-1) & np.any(p1 != 0, axis=-1))[..., None]
        near = np.where(w < 0.5, p0, p1)
        out.append(np.where(both, (1 - w) * p0 + w * p1, near).astype(np.float32))
    return out

def augment(rng, pose, face, lh, rh, mirror_p):
    pose, face, lh, rh = time_warp(rng, (pose, face, lh, rh))
    B, T = pose.shape[:2]
    # مرآة
    m = rng.random(B) < mirror_p
    if m.any():
        for a in (pose, face, lh, rh): a[m, ..., 0] *= -1
        pm = pose[m]
        for i, j in [(11, 12), (13, 14), (15, 16)]:
            pm[:, :, [i, j]] = pm[:, :, [j, i]]
        pose[m] = pm
        face[m] = face[m][:, :, FACE_MIRROR]
        lh[m], rh[m] = rh[m].copy(), lh[m].copy()
    # اختلاف طول الأذرع بين الأشخاص + إزاحة مكان اليد
    for shoulder, joints, hand in [(11, [13, 15], lh), (12, [14, 16], rh)]:
        s = rng.uniform(0.85, 1.15, (B, 1, 1, 1)).astype(np.float32)
        shift = np.zeros((B, 1, 1, 3), np.float32); shift[..., :2] = rng.normal(0, 0.08, (B, 1, 1, 2))
        origin = pose[:, :, [shoulder]]
        ok_h = np.any(hand != 0, axis=-1, keepdims=True)
        wrist = hand[:, :, [0]]
        move = (s - 1) * (wrist - origin) + shift
        move[..., 2] = 0
        hand[:] = np.where(ok_h, hand + move, 0)
        for j in joints:
            ok_j = np.any(pose[:, :, [j]] != 0, axis=-1, keepdims=True)
            pose[:, :, [j]] = np.where(ok_j, origin + s * (pose[:, :, [j]] - origin) + shift, 0)
    # شكل اليد: دوران + طول كل إصبع
    for hand in (lh, rh):
        ok_h = np.any(hand != 0, axis=-1, keepdims=True)
        wrist = hand[:, :, [0]].copy()
        rel = hand - wrist
        fs = rng.uniform(0.9, 1.1, (B, 1, 5, 1)).astype(np.float32)
        rel[:, :, 1:] *= np.repeat(fs, 4, axis=2)
        hand[:] = np.where(ok_h, wrist + rel, 0)
        hand[:] = apply(hand, rot_scale(rng, B, 12, 0.9, 1.1), center=wrist[..., :2])
    # تحويل عام على كل الجسم
    M = rot_scale(rng, B, 8, 0.85, 1.15, shear=0.08)
    pose, face, lh, rh = (apply(a, M) for a in (pose, face, lh, rh))
    # ضجيج + إخفاء يد بشكل عشوائي
    out = [np.where(a != 0, a + rng.normal(0, 0.008, a.shape).astype(np.float32), 0) for a in (pose, face, lh, rh)]
    for h in out[2:]:
        h[rng.random((B, T)) < 0.08] = 0
    return out

def diff_t(a):
    d = np.zeros_like(a); d[:, 1:] = a[:, 1:] - a[:, :-1]
    return d

def features(pose, face, lh, rh):
    B, T = pose.shape[:2]
    body = pose[:, :, BODY, :2].copy()
    for k in range(len(BODY)):
        ok = np.any(body[:, :, k] != 0, axis=-1)
        body[:, :, k] = fill_time(body[:, :, [k]], ok)[:, :, 0]
    nose = body[:, :, 0]
    hands, locs, wrists = [], [], []
    for h, w in ((lh, 5), (rh, 6)):
        ok = present(h)
        hf = fill_time(h, ok)
        has = ok.any(1)[:, None, None]
        rel = hf - hf[:, :, [0]]
        palm = np.linalg.norm(rel[:, :, 9], axis=-1)[..., None, None]
        shape = rel / np.maximum(palm, 0.05)
        bones = shape[:, :, 1:] - shape[:, :, PARENT]
        bones /= np.linalg.norm(bones, axis=-1, keepdims=True) + 1e-6
        s = shape[:, :, 1:].reshape(B, T, 60)
        hands += [np.clip(s, -4, 4), bones.reshape(B, T, 60), np.clip(diff_t(s), -3, 3),
                  ok[..., None].astype(np.float32)]
        wrist = np.where(has, hf[:, :, 0, :2], body[:, :, w])        # اليد ما انكشفت أبداً: رسغ الـ pose
        tip = np.where(has, hf[:, :, 8, :2], wrist)
        locs += [wrist, wrist - nose, tip - nose, diff_t(wrist)]
        wrists.append(wrist)
    loc = np.concatenate(locs + [wrists[0] - wrists[1], body.reshape(B, T, -1),
                                 diff_t(body).reshape(B, T, -1)], axis=-1)
    f = face[:, :, FACE, :2]
    scale = np.linalg.norm(face[:, :, 20, :2] - face[:, :, 29, :2], axis=-1)[..., None, None]
    f = np.where(scale > 1e-4, (f - f.mean(2, keepdims=True)) / np.maximum(scale, 1e-4), 0)
    out = (np.concatenate(hands, -1), loc, np.clip(f.reshape(B, T, -1), -3, 3))
    return tuple(np.nan_to_num(a).astype(np.float32) for a in out)

def make_batch(x, train, rng, cfg):
    parts = split_parts(x.astype(np.float32), cfg['aspect'])
    if train:
        parts = augment(rng, *parts, cfg['mirror_p'])
    return features(*parts)

