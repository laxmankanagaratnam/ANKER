"""ANKER, a field-anchored noise removal for stellar clusters.

A candidate is a group of stars that holds a cluster and some field stars, for
example one group found by a clustering algorithm. ANKER works out which of
them belong to the cluster. It never builds a model of the field. Instead it
measures the density of all stars in the region with a kernel density
estimate and fits a single Gaussian in (parallax, pmra, pmdec) against that
measured density. What the Gaussian cannot explain is field.

For a star at sky position p = (ra, dec) with v = (parallax, pmra, pmdec):

    t(v | p) = g(v | p) / Z(p)
    r        = min(pi * N(v; mu, Sigma) / t(v | p), 1)

g is the density of v among all stars of the region at position p, and Z(p)
is the share of the stars around p that are in the candidate, so t is the
density the candidate would have if it were nothing but field. A star is a
member when r > 1/2. pi, mu and Sigma come from a fixed-point iteration that
is started twice, once from the density ranking of the stars and once from a
small Gaussian at the densest star. We keep the second; the first only tells
us whether the answer depends on where the fit starts. The members of one fit
become the candidate of the next, until the member set stops changing.

    import pandas as pd
    import anker

    stars = pd.read_csv('ngc2451a.csv')
    labels = anker.remove_noise(stars)      # 0 for members, -1 for field

The table needs Gaia's column names: ra, dec, parallax, pmra, pmdec, the three
errors and the three correlations listed below.
"""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import median_abs_deviation

P_COLS = ['ra', 'dec']
V_COLS = ['parallax', 'pmra', 'pmdec']
ERR_COLS = ['parallax_error', 'pmra_error', 'pmdec_error']
CORR_COLS = ['parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr']

PEAK_NEIGHBOURS = 50        # stars around the density peak that set the width of the second start
GRID_MAX = 1000             # at most this many grid cells per sky axis
KERNEL_CELLS = 10_000_000   # largest block of kernel values held at once, about 80 MB


def remove_noise(stars, labels=None, density=None, kde=None,
                 max_passes=100, max_iter=200, tol=1e-6, report=None):
    """Clean every candidate in `stars` and return the new labels.

    stars   : DataFrame, one row per star. It should hold the whole region
              the candidates come from, not only the candidates, because the
              field is measured from it.
    labels  : candidate number of each star, -1 for stars in no candidate.
              Without labels the whole table is one candidate.
    density : any density estimate per star. It only decides where the fit
              starts. By default knn_density(stars).
    kde     : a RegionKDE of the same table. Building it is the slow part, so
              build it once if you clean several label sets of one region.
    report  : give a list and it receives one dict per candidate: how many
              stars it had and kept, how it ended ('kept', 'no cluster' or
              'collapsed', the last when a later pass lost every member),
              the number of passes, and whether both starts agreed and
              converged in every pass.

    Returns integer labels: -1 for field and 0, 1, 2, ... for the clusters
    that survive, in the order of their candidate numbers.
    """
    n = len(stars)
    labels = np.zeros(n, dtype=int) if labels is None else np.asarray(labels).astype(int)
    if len(labels) != n:
        raise ValueError('labels and stars have different lengths')
    density = knn_density(stars) if density is None else np.asarray(density, float)
    if kde is None:
        kde = RegionKDE(stars)
    elif kde.n != n:
        raise ValueError('the RegionKDE was built for another table')

    V = stars[V_COLS].to_numpy(float)
    S = measurement_covariances(stars)
    out = np.full(n, -1)
    n_clusters = 0

    for c in np.unique(labels[labels > -1]):
        cand = labels == c
        n_cand = int(cand.sum())
        status, agree, converged = 'kept', True, True
        for n_pass in range(1, max_passes + 1):
            idx = np.flatnonzero(cand)
            log_t = kde.log_g[idx] - kde.log_window(cand)
            r, info = fit(V[idx], S[idx], log_t, density[idx], max_iter, tol)
            agree &= not info['ambiguous']
            converged &= info['converged_both']
            members = np.zeros(n, dtype=bool)
            members[idx[r > 0.5]] = True
            if info['dead'] or not members.any():
                status = 'no cluster' if n_pass == 1 else 'collapsed'
                break
            if (members == cand).all():
                break
            cand = members
        if status == 'kept':
            out[cand] = n_clusters
            n_clusters += 1
        if report is not None:
            report.append(dict(candidate=int(c), n_stars=n_cand,
                               n_members=int(cand.sum()) if status == 'kept' else 0,
                               status=status, passes=n_pass,
                               starts_agree=bool(agree), converged=bool(converged)))
    return out


def fit(V, S, log_t, density, max_iter=200, tol=1e-6):
    """One decomposition of one candidate window.

    V (n, 3) is parallax, pmra, pmdec, S (n, 3, 3) the measurement
    covariances, log_t the log of the field-only density t and `density` any
    density estimate, used only for the starts. Returns the scores r and a
    dict with pi, mu, Sigma and how the iteration went.

    The two starts usually reach the same members. When both find members
    but not the same ones, info['ambiguous'] is True.
    """
    r_rank, info_rank = _iterate(V, S, log_t, _rank_start(density), max_iter, tol)
    r, info = _iterate(V, S, log_t, _peak_start(V, S, log_t, density), max_iter, tol)
    a, b = r_rank > 0.5, r > 0.5
    union = (a | b).sum()
    info.update(ambiguous=bool(a.any() and b.any() and not np.array_equal(a, b)),
                jaccard_starts=float((a & b).sum() / union) if union else 1.0,
                converged_both=info_rank['converged'] and info['converged'],
                n_members_rank=int(a.sum()))
    return r, info


def _iterate(V, S, log_t, r, max_iter, tol):
    """Fixed-point iteration from the start scores r: weighted mean and
    covariance of the stars (never narrower than the typical measurement
    error), pi = mean(r), new r = min(pi N / t, 1), damped by one half."""
    n, d = V.shape
    r = np.clip(np.asarray(r, float), 0.0, 1.0).copy()
    var = S[:, np.arange(d), np.arange(d)]
    order = np.argsort(var, axis=0)
    var_sorted = np.take_along_axis(var, order, axis=0)
    delta = np.inf
    for it in range(max_iter):
        sr = r.sum()
        # a 3x3 covariance needs at least d + 2 = 5 stars' worth of weight
        if sr < d + 2:
            return np.zeros(n), dict(dead=True, n_iter=it, pi=0.0, mu=None,
                                     Sigma=None, converged=True)
        w = r / sr
        mu = w @ V
        dV = V - mu
        Sig = (dV * w[:, None]).T @ dV
        # the floor is the r-weighted median of the measurement variances, per axis
        floor = np.empty(d)
        for k in range(d):
            cw = np.cumsum(r[order[:, k]])
            floor[k] = var_sorted[min(np.searchsorted(cw, 0.5 * cw[-1]), n - 1), k]
        Sig = _floor_cov(Sig, np.diag(floor))
        pi = sr / n
        log_ratio = np.log(pi) + _mvn_logpdf(V, mu, Sig) - log_t
        r_new = np.exp(np.minimum(log_ratio, 0.0))
        delta = float(np.abs(r_new - r).max())
        r = 0.5 * (r + r_new)
        if delta <= tol:
            break
    return r, dict(dead=False, n_iter=it + 1, pi=float(pi), mu=mu, Sigma=Sig,
                   converged=bool(delta <= tol))


def _rank_start(density):
    """Start scores from the density ranking, spread evenly over (0, 1)."""
    n = len(density)
    r0 = np.empty(n)
    r0[np.argsort(density, kind='stable')] = (np.arange(n) + 0.5) / n
    return r0


def _peak_start(V, S, log_t, density):
    """Start scores from a Gaussian at the densest star with pi = 1/2, as wide
    as its PEAK_NEIGHBOURS nearest neighbours in v. This start finds a small
    cluster even when it sits inside a much larger candidate."""
    i0 = int(np.argmax(density))
    d = V.shape[1]
    _, nn = cKDTree(V).query(V[i0], k=min(PEAK_NEIGHBOURS, len(V)))
    nn = np.atleast_1d(nn)
    if len(nn) > 1:
        Sig0 = np.cov(V[nn].T)
    else:   # a single star has no spread, so use the typical measurement error
        Sig0 = np.diag(np.median(S[:, np.arange(d), np.arange(d)], axis=0))
    log_ratio = np.log(0.5) + _mvn_logpdf(V, V[i0], Sig0) - log_t
    return np.exp(np.minimum(log_ratio, 0.0))


def _floor_cov(Sig, floor):
    """Sig, widened where it is narrower than `floor` in some direction (the
    negative eigenvalues of Sig - floor are set to zero). A cluster cannot be
    narrower than the errors its stars are measured with."""
    B = 0.5 * ((Sig - floor) + (Sig - floor).T)
    w, U = np.linalg.eigh(B)
    return floor + (U * np.maximum(w, 0.0)) @ U.T


def _mvn_logpdf(X, mean, cov):
    d = X.shape[1]
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(cov + 1e-10 * np.trace(cov) / d * np.eye(d))
    z = solve_triangular(L, (X - mean).T, lower=True)
    return -0.5 * (d * np.log(2 * np.pi) + 2.0 * np.log(np.diag(L)).sum()
                   + np.einsum('ij,ij->j', z, z))


class RegionKDE:
    """Density of the whole region, the anchor the field is measured against.

    log_g[i] is log g(v_i | p_i): the density of (parallax, pmra, pmdec) among
    the stars at star i's sky position. The kernel is a Gaussian with Scott's
    bandwidth on MAD-scaled coordinates, and the sums run over every pair of
    stars, so the time grows with the square of the number of stars: well
    under a minute at ten thousand, about half an hour at four hundred
    thousand. `workers` spreads the work over threads.

    It does not depend on the candidates. Save it with save() and read it back
    with RegionKDE.load() if the region is large.
    """

    def __init__(self, stars, workers=1, _log_g=None):
        P = stars[P_COLS].to_numpy(float)
        X = np.hstack([P, stars[V_COLS].to_numpy(float)])
        self.n, d = X.shape
        mad = median_abs_deviation(X, axis=0, scale='normal')
        self.mad = np.where(mad <= 0, 1.0, mad)
        self.h = self.n ** (-1.0 / (d + 4))
        if _log_g is not None:
            self.log_g = _log_g
        else:
            Zh = ((X - np.median(X, axis=0)) / self.mad) / self.h
            log_norm_v = (1.5 * np.log(2 * np.pi) + 3 * np.log(self.h)
                          + np.log(self.mad[2:]).sum())
            # g(v | p) is the joint kernel sum in five dimensions over the
            # one in position alone
            G5 = _kernel_sums(Zh, workers)
            G2 = _kernel_sums(Zh[:, :2], workers)
            self.log_g = np.log(G5) - np.log(G2) - log_norm_v
        self._build_grid(P)

    def _build_grid(self, P):
        """Sky grid for Z(p). The smoothing width is the kernel width in
        position, h * MAD, and a cell is a third of it."""
        sig = self.h * self.mad[:2]
        lo, hi = P.min(axis=0), P.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        cells = np.minimum(np.ceil(span / (sig / 3.0)).astype(int) + 1, GRID_MAX)
        cells = np.maximum(cells, 8)
        width = span / cells
        idx = np.minimum(((P - lo) / width).astype(int), cells - 1)
        self._cells = tuple(cells)
        self._sig = sig / width
        self._idx = (idx[:, 0], idx[:, 1])
        total = np.zeros(self._cells)
        np.add.at(total, self._idx, 1.0)
        self._total = gaussian_filter(total, self._sig, mode='constant')

    def log_window(self, in_candidate):
        """log Z(p) for the stars of a candidate (boolean mask over the
        region): the smoothed share of the stars near p that are in it."""
        ci = (self._idx[0][in_candidate], self._idx[1][in_candidate])
        b = np.zeros(self._cells)
        np.add.at(b, ci, 1.0)
        b = gaussian_filter(b, self._sig, mode='constant')
        Z = np.clip(b[ci] / np.maximum(self._total[ci], 1e-300), 1e-10, 1.0)
        return np.log(Z)

    def save(self, path):
        np.savez_compressed(path, log_g=self.log_g, n=self.n)

    @classmethod
    def load(cls, path, stars):
        z = np.load(path)
        if int(z['n']) != len(stars):
            raise ValueError('this KDE was built for another table')
        return cls(stars, _log_g=z['log_g'].copy())


def _kernel_sums(Zh, workers=1):
    """sum over j of exp(-|z_i - z_j|^2 / 2) for every i, the star itself
    included. Done in blocks of rows so the memory stays bounded; threads
    help a little because numpy releases the GIL in the heavy steps."""
    sq = np.einsum('ij,ij->i', Zh, Zh)
    out = np.empty(len(Zh))
    chunk = max(1, min(1000, KERNEL_CELLS // max(len(Zh), 1)))

    def block(a):
        b = min(a + chunk, len(Zh))
        d2 = sq[a:b, None] + sq[None, :] - 2.0 * (Zh[a:b] @ Zh.T)
        np.maximum(d2, 0.0, out=d2)
        out[a:b] = np.exp(-0.5 * d2).sum(axis=1)

    starts = range(0, len(Zh), chunk)
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(block, starts))
    else:
        for a in starts:
            block(a)
    return out


def measurement_covariances(stars):
    """3x3 Gaia covariance of (parallax, pmra, pmdec) for every star. A
    missing error becomes the median of its column, a missing correlation
    zero."""
    e = stars.reindex(columns=ERR_COLS).to_numpy(float)
    for k in range(3):
        col = e[:, k]
        col[~np.isfinite(col)] = np.nanmedian(col) if np.isfinite(col).any() else 0.05
    c = stars.reindex(columns=CORR_COLS).to_numpy(float)
    c[~np.isfinite(c)] = 0.0
    S = np.zeros((len(stars), 3, 3))
    S[:, 0, 0] = e[:, 0] ** 2
    S[:, 1, 1] = e[:, 1] ** 2
    S[:, 2, 2] = e[:, 2] ** 2
    S[:, 0, 1] = S[:, 1, 0] = c[:, 0] * e[:, 0] * e[:, 1]
    S[:, 0, 2] = S[:, 2, 0] = c[:, 1] * e[:, 0] * e[:, 2]
    S[:, 1, 2] = S[:, 2, 1] = c[:, 2] * e[:, 1] * e[:, 2]
    return S


def knn_density(stars, k=20):
    """A plain kNN density in (ra, dec, parallax, pmra, pmdec), every axis
    divided by its MAD: one over the root mean square distance to the k
    nearest neighbours. ANKER only uses it to pick its starting points."""
    X = stars[P_COLS + V_COLS].to_numpy(float)
    mad = median_abs_deviation(X, axis=0)
    X = (X - np.median(X, axis=0)) / np.where(mad == 0, 1.0, mad)
    dist, _ = cKDTree(X).query(X, k=k + 1, workers=-1)
    return 1.0 / np.sqrt(np.mean(np.square(dist[:, 1:]), axis=1))
