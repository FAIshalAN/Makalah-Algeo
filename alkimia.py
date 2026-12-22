import csv
from itertools import combinations
import numpy as np
from scipy.stats import spearmanr


def baca_data(berkas):
    with open(berkas, encoding="utf-8") as f:
        baris = list(csv.reader(f))[1:]
    return {b[0]: b[1:] for b in baris}


def bangun_matriks(data):
    bahan = sorted(data)
    efek = sorted({e for daftar in data.values() for e in daftar})
    kolom = {e: c for c, e in enumerate(efek)}
    M = np.zeros((len(bahan), len(efek)), dtype=int)
    for i, b in enumerate(bahan):
        for e in data[b]:
            M[i, kolom[e]] = 1
    return bahan, efek, M


def campur(M, indeks):
    # efek muncul jika dimiliki sedikitnya dua bahan, persamaan (8)
    jumlah = M[list(indeks)].sum(axis=0)
    return np.flatnonzero(jumlah >= 2)


def cari_pasangan(M, target):
    q = np.zeros(M.shape[1], dtype=int)
    q[target] = 1
    calon = np.flatnonzero(M @ q == q.sum())
    return [(i, j) for i, j in combinations(calon, 2)]


def cari_tripel(M, target):
    T = M[:, target]
    return [t for t in combinations(range(len(M)), 3)
            if (T[list(t)].sum(axis=0) >= 2).all()]


def cosine(X):
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    return U @ U.T


def bobot_idf(M):
    return np.log(M.shape[0] / M.sum(axis=0))


def iterasi_pangkat(A, tol=1e-10, maks=1000):
    v = np.ones(A.shape[0]) / np.sqrt(A.shape[0])
    for k in range(1, maks + 1):
        y = A @ v
        baru = y / np.linalg.norm(y)
        if np.linalg.norm(baru - v) < tol:
            return baru @ A @ baru, baru, k
        v = baru
    raise RuntimeError("tidak konvergen")


def hitung():
    bahan, efek, M = bangun_matriks(baca_data("bahan-efek.csv"))
    n = len(bahan)
    S = M @ M.T
    Cw = cosine(M * bobot_idf(M))
    A = (S - 4 * np.eye(n)).astype(float)
    lam, v1, langkah = iterasi_pangkat(A)
    return dict(bahan=bahan, efek=efek, M=M, S=S, Cw=Cw, A=A,
                lam=lam, v1=v1, langkah=langkah)

# Validasi dengan resep acuan dan hasil perhitungan
def main():
    h = hitung()
    bahan, efek, M, S, Cw, A, v1 = (h[k] for k in
                                    ("bahan", "efek", "M", "S", "Cw", "A", "v1"))
    n = len(bahan)
    ib = {b: i for i, b in enumerate(bahan)}
    ie = {e: c for c, e in enumerate(efek)}
    nama = lambda idx: ", ".join(efek[c] for c in campur(M, idx))
    print(f"Matriks M: {n} bahan x {len(efek)} efek")

    print("\n[V.A] Validasi resep acuan")
    with open("validasi.csv", encoding="utf-8") as f:
        uji = list(csv.DictReader(f))
    cocok = 0
    for r in uji:
        hasil = set(nama([ib[b] for b in r["bahan"].split("; ")]).split(", "))
        if hasil == set(r["efek"].split("; ")):
            cocok += 1
        else:
            print("  Tidak cocok:", r["bahan"])
    print(f"  Cocok: {cocok}/{len(uji)}")

    print("\n[V.B] Pasangan dan tripel")
    i, j = np.triu_indices(n, 1)
    s = S[i, j]
    tripel = sum(len(campur(M, t)) > 0 for t in combinations(range(n), 3))
    print(f"  Pasangan efek bersama 0..4: {np.bincount(s).tolist()}")
    print(f"  Pasangan menghasilkan ramuan: {(s >= 1).sum()} dari {len(s)}")
    print(f"  Tripel menghasilkan ramuan: {tripel}")
    for p in np.flatnonzero(s >= 3):
        print(f"  s = {s[p]}: {bahan[i[p]]} + {bahan[j[p]]} -> {nama((i[p], j[p]))}")

    print("\n[V.C] Pencarian resep")
    for target in (["Restore Health", "Fortify Health"],
                   ["Fortify Enchanting", "Fortify Smithing"]):
        idx = [ie[e] for e in target]
        pasangan, tripel = cari_pasangan(M, idx), cari_tripel(M, idx)
        print(f"  {' + '.join(target)}: {len(pasangan)} pasangan, {len(tripel)} tripel")
        for t in pasangan + tripel[:3]:
            print(f"    {' + '.join(bahan[k] for k in t)} -> {nama(t)}")

    print("\n[V.D] Cosine similarity")
    print(f"  Maks |cos - s/4| = {np.abs(cosine(M)[i, j] - s / 4).max():.1e}")
    print(f"  Nilai cos_w berbeda (pasangan berhasil): "
          f"{len(set(Cw[i, j][s >= 1].round(9)))}")
    x = ib["Netch Jelly"]
    for y in sorted(np.flatnonzero(S[x] == 2), key=lambda y: -Cw[x, y]):
        print(f"  Kandidat pengganti Netch Jelly: {bahan[y]} ({Cw[x, y]:.3f})")
    for b in ("Netch Jelly", "Gleamblossom"):
        print(f"  {b} + Hawk Beak -> {nama((ib[b], ib['Hawk Beak'])) or 'gagal'}")

    print("\n[V.E] Vektor eigen dominan")
    d = A.sum(axis=1)
    print(f"  lambda1 = {h['lam']:.3f} ({h['langkah']} langkah), "
          f"eigvalsh = {np.linalg.eigvalsh(A)[-1]:.3f}")
    print(f"  Spearman(v1, d) = {spearmanr(v1, d).statistic:.3f}")
    for b in np.argsort(-v1)[:5]:
        print(f"  {bahan[b]:<18s} v1 = {v1[b]:.4f}  d = {d[b]:.0f}  "
              f"mitra = {(A[b] > 0).sum()}")
    u = M.T @ v1
    for e in np.argsort(-u)[:2]:
        print(f"  Bobot u {efek[e]} = {u[e]:.3f}")


if __name__ == "__main__":
    main()
