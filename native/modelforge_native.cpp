// ModelForge native accelerator (optional).
//
// Stateless numeric kernels that are measurably faster than the NumPy
// reference implementations in modelforge/native.py.  The engine never
// *requires* this module: topology always lives in Python where AI agents can
// introspect it; only these hot numeric kernels are shipped as C++.
//
// Build: pip install modelforge3d  (automatic when pybind11 + C++17 available)
// API mirrors modelforge/native.py exactly.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace {

using Vec3 = std::array<double, 3>;

inline Vec3 a2v(const double* p) { return {p[0], p[1], p[2]}; }

inline double dot3(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// ---------------------------------------------------------------------------
// uniform triangle grid shared by raycast / closest-point kernels
// ---------------------------------------------------------------------------

struct TriGrid {
    std::vector<Vec3> lo_of, hi_of;  // per-triangle bbox
    Vec3 lo, hi, cell;
    int res = 8;
    std::unordered_map<int64_t, std::vector<int>> buckets;

    static int64_t key(int x, int y, int z) {
        return (static_cast<int64_t>(x) << 42) | (static_cast<int64_t>(y) << 21) |
               static_cast<int64_t>(z);
    }

    TriGrid(const double* verts, ssize_t nv, const int64_t* tris, ssize_t nt) {
        (void)nv;
        res = static_cast<int>(std::cbrt(static_cast<double>(std::max<ssize_t>(nt, 1))) * 2.0);
        res = std::clamp(res, 4, 96);
        lo_of.resize(nt);
        hi_of.resize(nt);
        Vec3 glo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                 std::numeric_limits<double>::infinity()};
        Vec3 ghi{-glo[0], -glo[1], -glo[2]};
        for (ssize_t t = 0; t < nt; ++t) {
            Vec3 lo = a2v(verts + 3 * tris[3 * t]);
            Vec3 hi = lo;
            for (int k = 1; k < 3; ++k) {
                Vec3 p = a2v(verts + 3 * tris[3 * t + k]);
                for (int a = 0; a < 3; ++a) {
                    lo[a] = std::min(lo[a], p[a]);
                    hi[a] = std::max(hi[a], p[a]);
                }
            }
            lo_of[t] = lo;
            hi_of[t] = hi;
            for (int a = 0; a < 3; ++a) {
                glo[a] = std::min(glo[a], lo[a]);
                ghi[a] = std::max(ghi[a], hi[a]);
            }
        }
        this->lo = glo;
        this->hi = ghi;
        for (int a = 0; a < 3; ++a) {
            double span = std::max(hi[a] - lo[a], 1e-12);
            cell[a] = span / res;
        }
        for (ssize_t t = 0; t < nt; ++t) {
            int cl[3], ch[3];
            for (int a = 0; a < 3; ++a) {
                cl[a] = static_cast<int>(std::clamp((lo_of[t][a] - lo[a]) / cell[a], 0.0, res - 1e-6));
                ch[a] = static_cast<int>(std::clamp((hi_of[t][a] - lo[a]) / cell[a], 0.0, res - 1e-6));
            }
            for (int x = cl[0]; x <= ch[0]; ++x)
                for (int y = cl[1]; y <= ch[1]; ++y)
                    for (int z = cl[2]; z <= ch[2]; ++z)
                        buckets[key(x, y, z)].push_back(static_cast<int>(t));
        }
    }

    int cell_of(double x, double y, double z, int out[3]) const {
        for (int a = 0; a < 3; ++a) {
            double q = (a == 0 ? x : (a == 1 ? y : z));
            out[a] = static_cast<int>(std::clamp((q - lo[a]) / cell[a], 0.0, res - 1e-6));
        }
        return 0;
    }

    template <typename F>
    void visit_cells(int c0[3], int r, F&& f) const {
        for (int x = std::max(0, c0[0] - r); x <= std::min(res - 1, c0[0] + r); ++x)
            for (int y = std::max(0, c0[1] - r); y <= std::min(res - 1, c0[1] + r); ++y)
                for (int z = std::max(0, c0[2] - r); z <= std::min(res - 1, c0[2] + r); ++z) {
                    auto it = buckets.find(key(x, y, z));
                    if (it != buckets.end()) f(it->second);
                }
    }
};

// Ericson closest-point-on-triangle
inline Vec3 closest_on_tri(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 ab = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    Vec3 ac = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    Vec3 ap = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    Vec3 bp = {p[0] - b[0], p[1] - b[1], p[2] - b[2]};
    double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        double v = d1 / (d1 - d3);
        return {a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]};
    }
    Vec3 cp = {p[0] - c[0], p[1] - c[1], p[2] - c[2]};
    double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        double w = d2 / (d2 - d6);
        return {a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]};
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return {b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])};
    }
    double denom = 1.0 / (va + vb + vc);
    double v = vb * denom, w = vc * denom;
    return {a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w};
}

// Moller-Trumbore, returns t or -1
inline double ray_tri(const Vec3& o, const Vec3& d, const Vec3& v0, const Vec3& v1, const Vec3& v2) {
    Vec3 e1 = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
    Vec3 e2 = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
    Vec3 pv = cross3(d, e2);
    double det = dot3(e1, pv);
    if (std::abs(det) < 1e-12) return -1.0;
    double inv = 1.0 / det;
    Vec3 tv = {o[0] - v0[0], o[1] - v0[1], o[2] - v0[2]};
    double u = dot3(tv, pv) * inv;
    if (u < -1e-9 || u > 1.0 + 1e-9) return -1.0;
    Vec3 qv = cross3(tv, e1);
    double v = dot3(d, qv) * inv;
    if (v < -1e-9 || u + v > 1.0 + 1e-9) return -1.0;
    double t = dot3(e2, qv) * inv;
    return t > 1e-9 ? t : -1.0;
}

}  // namespace

// ---------------------------------------------------------------------------
// exported kernels
// ---------------------------------------------------------------------------

std::pair<py::array_t<double>, py::array_t<int64_t>> weld(py::array_t<double> pts, double tol) {
    auto buf = pts.request();
    ssize_t n = buf.shape[0];
    const double* p = static_cast<const double*>(buf.ptr);
    double inv = 1.0 / std::max(tol, 1e-12);
    double tol2 = tol * tol;

    std::unordered_map<int64_t, std::vector<int>> cells;
    std::vector<Vec3> reps;
    std::vector<int64_t> remap(n);
    for (ssize_t i = 0; i < n; ++i) {
        Vec3 x = a2v(p + 3 * i);
        int c[3] = {static_cast<int>(std::floor(x[0] * inv)), static_cast<int>(std::floor(x[1] * inv)),
                    static_cast<int>(std::floor(x[2] * inv))};
        int found = -1;
        for (int dx = -1; dx <= 1 && found < 0; ++dx)
            for (int dy = -1; dy <= 1 && found < 0; ++dy)
                for (int dz = -1; dz <= 1 && found < 0; ++dz) {
                    auto it = cells.find(TriGrid::key(c[0] + dx, c[1] + dy, c[2] + dz));
                    if (it == cells.end()) continue;
                    for (int r : it->second) {
                        Vec3 d{x[0] - reps[r][0], x[1] - reps[r][1], x[2] - reps[r][2]};
                        if (dot3(d, d) <= tol2) { found = r; break; }
                    }
                }
        if (found < 0) {
            found = static_cast<int>(reps.size());
            reps.push_back(x);
            cells[TriGrid::key(c[0], c[1], c[2])].push_back(found);
        }
        remap[i] = found;
    }
    py::array_t<double> out({static_cast<ssize_t>(reps.size()), static_cast<ssize_t>(3)});
    auto ob = out.request();
    for (size_t r = 0; r < reps.size(); ++r)
        for (int a = 0; a < 3; ++a)
            static_cast<double*>(ob.ptr)[3 * r + a] = reps[r][a];
    py::array_t<int64_t> rem(n);
    std::memcpy(rem.request().ptr, remap.data(), n * sizeof(int64_t));
    return {out, rem};
}

py::array_t<double> vertex_normals(py::array_t<double> pts, py::array_t<int64_t> tris) {
    auto vb = pts.request();
    auto tb = tris.request();
    ssize_t nv = vb.shape[0], nt = tb.shape[0];
    const double* p = static_cast<const double*>(vb.ptr);
    const int64_t* t = static_cast<const int64_t*>(tb.ptr);
    py::array_t<double> out({nv, static_cast<ssize_t>(3)});
    auto ob = out.request();
    double* nrm = static_cast<double*>(ob.ptr);
    std::memset(nrm, 0, nv * 3 * sizeof(double));
    for (ssize_t k = 0; k < nt; ++k) {
        Vec3 v0 = a2v(p + 3 * t[3 * k]);
        Vec3 v1 = a2v(p + 3 * t[3 * k + 1]);
        Vec3 v2 = a2v(p + 3 * t[3 * k + 2]);
        Vec3 fn = cross3({v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]},
                         {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]});
        for (int j = 0; j < 3; ++j) {
            double* n = nrm + 3 * t[3 * k + j];
            n[0] += fn[0]; n[1] += fn[1]; n[2] += fn[2];
        }
    }
    for (ssize_t i = 0; i < nv; ++i) {
        double* n = nrm + 3 * i;
        double l = std::sqrt(dot3({n[0], n[1], n[2]}, {n[0], n[1], n[2]}));
        if (l > 1e-12) { n[0] /= l; n[1] /= l; n[2] /= l; }
    }
    return out;
}

py::tuple closest_points(py::array_t<double> pts, py::array_t<int64_t> tris, py::array_t<double> queries) {
    auto vb = pts.request();
    auto tb = tris.request();
    auto qb = queries.request();
    ssize_t nt = tb.shape[0], nq = qb.shape[0];
    const double* p = static_cast<const double*>(vb.ptr);
    const int64_t* t = static_cast<const int64_t*>(tb.ptr);
    const double* q = static_cast<const double*>(qb.ptr);

    TriGrid grid(p, vb.shape[0], t, nt);

    py::array_t<double> out_pts({nq, static_cast<ssize_t>(3)});
    py::array_t<double> out_d(nq);
    py::array_t<int64_t> out_t(nq);
    auto ob = out_pts.request();
    auto odb = out_d.request();
    auto otb = out_t.request();
    double* op = static_cast<double*>(ob.ptr);
    double* od = static_cast<double*>(odb.ptr);
    int64_t* ot = static_cast<int64_t*>(otb.ptr);

    {   // GIL released for the pure-C++ compute loop only
        py::gil_scoped_release release;
        for (ssize_t i = 0; i < nq; ++i) {
            Vec3 x = a2v(q + 3 * i);
            int c[3];
            grid.cell_of(x[0], x[1], x[2], c);
            double best = std::numeric_limits<double>::infinity();
            Vec3 best_p = x;
            int64_t best_t = -1;
            double cell_diag = std::sqrt(grid.cell[0] * grid.cell[0] + grid.cell[1] * grid.cell[1] +
                                         grid.cell[2] * grid.cell[2]);
            for (int r = 0; r <= 2 * grid.res; ++r) {
                grid.visit_cells(c, r, [&](const std::vector<int>& ids) {
                    for (int ti : ids) {
                        Vec3 cp = closest_on_tri(x, a2v(p + 3 * t[3 * ti]),
                                                 a2v(p + 3 * t[3 * ti + 1]), a2v(p + 3 * t[3 * ti + 2]));
                        Vec3 d{x[0] - cp[0], x[1] - cp[1], x[2] - cp[2]};
                        double sq = dot3(d, d);
                        if (sq < best) { best = sq; best_p = cp; best_t = ti; }
                    }
                });
                if (best <= (r + 1) * (r + 1) * cell_diag * cell_diag) break;
            }
            op[3 * i] = best_p[0]; op[3 * i + 1] = best_p[1]; op[3 * i + 2] = best_p[2];
            od[i] = std::sqrt(best);
            ot[i] = best_t;
        }
    }
    return py::make_tuple(out_pts, out_d, out_t);
}

py::tuple raycast_batch(py::array_t<double> pts, py::array_t<int64_t> tris, py::array_t<double> origins,
                        py::array_t<double> dirs, double max_dist) {
    auto vb = pts.request();
    auto tb = tris.request();
    auto ob = origins.request();
    auto db = dirs.request();
    ssize_t nt = tb.shape[0], nr = ob.shape[0];
    const double* p = static_cast<const double*>(vb.ptr);
    const int64_t* t = static_cast<const int64_t*>(tb.ptr);
    const double* o = static_cast<const double*>(ob.ptr);
    const double* d = static_cast<const double*>(db.ptr);

    TriGrid grid(p, vb.shape[0], t, nt);

    py::array_t<double> out_d(nr);
    py::array_t<int64_t> out_t(nr);
    auto odb = out_d.request();
    auto otb = out_t.request();
    double* od = static_cast<double*>(odb.ptr);
    int64_t* ot = static_cast<int64_t*>(otb.ptr);

    {   // GIL released for the pure-C++ compute loop only
        py::gil_scoped_release release;
        for (ssize_t i = 0; i < nr; ++i) {
            Vec3 org = a2v(o + 3 * i);
            Vec3 dir = a2v(d + 3 * i);
            int c[3];
            grid.cell_of(org[0], org[1], org[2], c);
            double best = max_dist;
            int64_t best_t = -1;
            double cell_diag = std::sqrt(grid.cell[0] * grid.cell[0] + grid.cell[1] * grid.cell[1] +
                                         grid.cell[2] * grid.cell[2]);
            for (int r = 0; r <= 2 * grid.res && best == max_dist; ++r) {
                grid.visit_cells(c, r, [&](const std::vector<int>& ids) {
                    for (int ti : ids) {
                        double tt = ray_tri(org, dir, a2v(p + 3 * t[3 * ti]),
                                            a2v(p + 3 * t[3 * ti + 1]), a2v(p + 3 * t[3 * ti + 2]));
                        if (tt >= 0.0 && tt < best) { best = tt; best_t = ti; }
                    }
                });
                if (best < r * cell_diag) break;
            }
            od[i] = best_t >= 0 ? best : -1.0;
            ot[i] = best_t;
        }
    }
    return py::make_tuple(out_d, out_t);
}

PYBIND11_MODULE(_modelforge_native, m) {
    m.doc() = "ModelForge native accelerator kernels (C++17 / pybind11)";
    m.def("weld", &weld, py::arg("positions"), py::arg("tol"),
          "Grid-cluster weld; returns (merged_positions, remap).");
    m.def("vertex_normals", &vertex_normals, py::arg("positions"), py::arg("tris"),
          "Area-weighted smooth vertex normals.");
    m.def("closest_points", &closest_points, py::arg("verts"), py::arg("tris"), py::arg("points"),
          "Closest surface point per query; returns (points, distances, tri_ids).");
    m.def("raycast_batch", &raycast_batch, py::arg("verts"), py::arg("tris"), py::arg("origins"),
          py::arg("directions"), py::arg("max_dist") = 1e18,
          "Batched Moller-Trumbore raycast; returns (distances, tri_ids).");
}
