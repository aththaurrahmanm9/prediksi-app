"""Data contoh SINTETIS berformat PBDB, hanya untuk mencoba aplikasi.

Angka okupansi dibangkitkan secara acak dari empat "komunitas" rekaan, jadi
BUKAN data fosil asli dan tidak boleh dipakai untuk kesimpulan ilmiah.
Gunakan unduhan asli dari https://paleobiodb.org untuk analisis sebenarnya.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# genus -> (phylum, class); pemetaan disederhanakan untuk keperluan demo.
TAXONOMY = {
    "Olenellus": ("Arthropoda", "Trilobita"),
    "Redlichia": ("Arthropoda", "Trilobita"),
    "Elrathia": ("Arthropoda", "Trilobita"),
    "Paradoxides": ("Arthropoda", "Trilobita"),
    "Bathyuriscus": ("Arthropoda", "Trilobita"),
    "Olenoides": ("Arthropoda", "Trilobita"),
    "Ptychagnostus": ("Arthropoda", "Trilobita"),
    "Obolella": ("Brachiopoda", "Lingulata"),
    "Lingulella": ("Brachiopoda", "Lingulata"),
    "Kutorgina": ("Brachiopoda", "Kutorginata"),
    "Micromitra": ("Brachiopoda", "Paterinata"),
    "Hyolithes": ("Hyolitha", "Hyolitha"),
    "Helcionella": ("Mollusca", "Helcionelloida"),
    "Archaeocyathus": ("Archaeocyatha", "Archaeocyatha"),
    "Ajacicyathus": ("Archaeocyatha", "Archaeocyatha"),
    "Coscinocyathus": ("Archaeocyatha", "Archaeocyatha"),
    "Girvanella": ("Cyanobacteria", "Cyanophyceae"),
    "Epiphyton": ("Cyanobacteria", "Cyanophyceae"),
    "Choia": ("Porifera", "Demospongiae"),
    "Vauxia": ("Porifera", "Demospongiae"),
    "Waptia": ("Arthropoda", "Hymenocarina"),
    "Canadaspis": ("Arthropoda", "Hymenocarina"),
    "Marrella": ("Arthropoda", "Marrellomorpha"),
    "Burgessia": ("Arthropoda", "Hymenocarina"),
    "Anomalocaris": ("Arthropoda", "Dinocaridida"),
    "Ottoia": ("Priapulida", "Priapulida"),
}

# Bobot kemunculan genus di tiap komunitas rekaan.
COMMUNITIES = {
    "trilobit": {"Olenellus": 5, "Redlichia": 5, "Elrathia": 4, "Paradoxides": 3,
                 "Bathyuriscus": 3, "Ptychagnostus": 2, "Hyolithes": 1, "Obolella": 1},
    "brakiopoda": {"Obolella": 5, "Lingulella": 5, "Kutorgina": 4, "Micromitra": 3,
                   "Hyolithes": 3, "Helcionella": 3, "Redlichia": 1},
    "terumbu": {"Archaeocyathus": 6, "Ajacicyathus": 4, "Coscinocyathus": 3,
                "Girvanella": 3, "Epiphyton": 2, "Hyolithes": 1, "Olenellus": 1, "Choia": 1},
    "tubuh_lunak": {"Waptia": 4, "Canadaspis": 4, "Marrella": 3, "Burgessia": 3,
                    "Choia": 4, "Vauxia": 4, "Anomalocaris": 2, "Ottoia": 2, "Olenoides": 2},
}
# Pusat koordinat (lat, lng, negara) tiap komunitas — hanya hiasan peta.
CENTERS = {
    "trilobit": [(37.0, -113.0, "US"), (50.0, 92.0, "RU")],
    "brakiopoda": [(30.0, 104.0, "CN"), (-33.0, 138.0, "AU")],
    "terumbu": [(-30.0, 137.0, "AU"), (56.0, 98.0, "RU")],
    "tubuh_lunak": [(51.4, -116.5, "CA"), (25.0, 103.0, "CN")],
}
STAGES = [
    ("Stage 3", 521.0, 514.0), ("Stage 4", 514.0, 509.0), ("Wuliuan", 509.0, 504.5),
    ("Drumian", 504.5, 500.5), ("Guzhangian", 500.5, 497.0), ("Paibian", 497.0, 494.0),
    ("Jiangshanian", 494.0, 489.5), ("Stage 10", 489.5, 485.4),
]


def make_demo_data(n_collections: int = 160, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    genera = list(TAXONOMY)
    names = list(COMMUNITIES)
    rows = []
    occ_no = 1
    for cid in range(1, n_collections + 1):
        comm = names[(cid - 1) % len(names)]
        w = np.array([COMMUNITIES[comm].get(g, 0.0) for g in genera], dtype=float)
        p = 0.85 * w / w.sum() + 0.15 / len(genera)  # 15% "noise" lintas komunitas
        n_occ = int(rng.integers(10, 45))
        drawn = rng.choice(genera, size=n_occ, p=p / p.sum())
        stage, old, young = STAGES[int(rng.integers(0, len(STAGES)))]
        lat0, lng0, cc = CENTERS[comm][int(rng.integers(0, 2))]
        lat, lng = lat0 + rng.normal(0, 3), lng0 + rng.normal(0, 3)
        for g in drawn:
            phylum, cls = TAXONOMY[g]
            rows.append(
                {
                    "occurrence_no": occ_no, "collection_no": 10000 + cid,
                    "identified_name": g, "accepted_name": g, "accepted_rank": "genus",
                    "early_interval": stage, "late_interval": "",
                    "max_ma": old, "min_ma": young,
                    "lng": round(lng, 3), "lat": round(lat, 3), "cc": cc,
                    "phylum": phylum, "class": cls, "genus": g,
                }
            )
            occ_no += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    make_demo_data().to_csv("data/contoh_data_pbdb_sintetis.csv", index=False)
    print("Tersimpan: data/contoh_data_pbdb_sintetis.csv")
