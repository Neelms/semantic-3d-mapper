"""A small sparse TSDF (truncated signed distance) fusion in NumPy.

Why not Open3D's ScalableTSDFVolume: in testing it returned an empty map, even on Open3D's own sample
data, so this does the same job with nothing but NumPy and is easy to read.

How it works
  Each depth pixel says "the surface is D metres away along this camera ray". We sample the ray at a
  few points from D - trunc to D + trunc. A sample in front of the surface gets a positive signed
  distance, one behind it a negative one (scaled to [-1, 1]). Every sample lands in a voxel, and each
  voxel keeps a running sum of (signed distance, weight, colour). After all frames, a voxel's value is
  the average vote of every frame that saw it. The surface is where that average changes sign between
  neighbouring voxels; one point is placed there by linear interpolation.
  If frames disagree about where a surface is by less than about trunc, their votes average into ONE
  surface in between, instead of the stacked copies you get by just piling up points.
"""
import numpy as np

_BITS = 21
_OFF = 1 << (_BITS - 1)          # voxel indices from -2^20 to 2^20 - 1 (about +-13 km at 1.25 cm)
_MASK = (1 << _BITS) - 1


def _encode(ijk):
    ijk = ijk + _OFF
    return (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]


def _decode(keys):
    return np.stack([(keys >> (2 * _BITS)) & _MASK, (keys >> _BITS) & _MASK, keys & _MASK], axis=1) - _OFF


def _reduce(keys, *vals):
    """Sum vals over equal keys. Returns sorted unique keys and the summed values."""
    uk, inv = np.unique(keys, return_inverse=True)
    out = []
    for v in vals:
        if v.ndim == 1:
            out.append(np.bincount(inv, weights=v, minlength=len(uk)))
        else:
            out.append(np.stack([np.bincount(inv, weights=v[:, c], minlength=len(uk)) for c in range(v.shape[1])], 1))
    return (uk, *out)


class TSDF:
    def __init__(self, voxel=0.0125, trunc=0.05, stride=2, merge_every=20):
        self.voxel, self.trunc, self.stride, self.merge_every = voxel, trunc, stride, merge_every
        n = int(np.ceil(2 * trunc / voxel)) + 1          # about one sample per voxel along the band
        self.offsets = np.linspace(-trunc, trunc, n)      # metres along the ray, relative to the surface
        self.keys = np.zeros(0, np.int64)
        self.sdf = np.zeros(0)
        self.w = np.zeros(0)
        self.rgb = np.zeros((0, 3))
        self._pending = []

    def integrate(self, depth, mask, rgb, K, R_cw, t_cw):
        """depth: HxW metres; mask: HxW bool; rgb: HxWx3 uint8; K = (fx, fy, cx, cy);
        R_cw (3x3), t_cw (3,): camera -> world, so p_world = R_cw @ p_cam + t_cw."""
        fx, fy, cx, cy = K
        s = self.stride
        z = depth[::s, ::s]
        m = mask[::s, ::s] & (z > 0)
        v, u = np.nonzero(m)
        u, v = u * s, v * s
        z = depth[v, u]
        col = rgb[v, u, :3].astype(np.float64) / 255.0
        p = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], 1)     # surface point, camera frame
        dist = np.linalg.norm(p, axis=1)
        ray = p / dist[:, None]
        # samples along each ray: shape (pixels, n_samples, 3)
        q = (dist[:, None, None] + self.offsets[None, :, None]) * ray[:, None, :]
        q = q.reshape(-1, 3) @ R_cw.T + t_cw
        sdf = np.tile(-self.offsets / self.trunc, len(z))               # + in front of the surface, - behind
        colr = np.repeat(col, len(self.offsets), axis=0)
        keys = _encode(np.floor(q / self.voxel).astype(np.int64))
        k, ssum, wsum, csum = _reduce(keys, sdf, np.ones(len(keys)), colr)
        # one vote per voxel per frame: average this frame's samples inside the voxel first
        self._pending.append((k, ssum / wsum, np.ones(len(k)), csum / wsum[:, None]))
        if len(self._pending) >= self.merge_every:
            self._merge()

    def _merge(self):
        if not self._pending:
            return
        ks = [self.keys] + [p[0] for p in self._pending]
        sd = [self.sdf * self.w] + [p[1] * p[2] for p in self._pending]
        ws = [self.w] + [p[2] for p in self._pending]
        cs = [self.rgb * self.w[:, None]] + [p[3] * p[2][:, None] for p in self._pending]
        k, ssum, wsum, csum = _reduce(np.concatenate(ks), np.concatenate(sd), np.concatenate(ws),
                                      np.concatenate(cs))
        self.keys, self.w = k, wsum
        self.sdf, self.rgb = ssum / wsum, csum / wsum[:, None]
        self._pending = []

    def extract(self, min_weight=1):
        """Points where the averaged signed distance changes sign between neighbouring voxels."""
        self._merge()
        ok = self.w >= min_weight
        keys, sdf, rgb = self.keys[ok], self.sdf[ok], self.rgb[ok]
        ijk = _decode(keys)
        pts, cols = [], []
        for axis in range(3):
            step = np.zeros(3, np.int64)
            step[axis] = 1
            nb = _encode(ijk + step)
            j = np.searchsorted(keys, nb)
            j[j == len(keys)] = 0
            has = keys[j] == nb
            a, b = np.nonzero(has)[0], j[has]
            cross = sdf[a] * sdf[b] < 0
            a, b = a[cross], b[cross]
            f = sdf[a] / (sdf[a] - sdf[b])                                  # 0..1 from voxel a toward b
            centre = (ijk[a] + 0.5) * self.voxel
            pts.append(centre + f[:, None] * step * self.voxel)
            cols.append(rgb[a] + f[:, None] * (rgb[b] - rgb[a]))
        return np.concatenate(pts), np.clip(np.concatenate(cols), 0, 1)
