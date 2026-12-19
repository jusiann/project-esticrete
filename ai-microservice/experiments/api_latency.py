"""API uçlarının yanıt süresi (süreç içi istemciyle; ağ gecikmesi yok). Modeller models/ altında olmalı."""

import statistics
import time

from fastapi.testclient import TestClient

from esticrete_ai.api.app import app

REQUESTS = {
    "/v1/duration/predict": {
        "grossAreaM2": 12000,
        "region": "Ege",
        "startQuarter": 2,
        "unitCount": 96,
        "blockCount": 3,
    },
    "/v1/estimate": {"grossAreaM2": 12000, "province": "İzmir", "includeItems": False},
    "/v1/cost/estimate": {
        "grossAreaM2": 5600,
        "floorCount": 7,
        "unitCount": 40,
        "blockCount": 2,
    },
    "/v1/completion/project": {"grossAreaM2": 12000, "region": "Ege", "zoning": {"maxFloors": 6}},
    "/v1/parcel/limits": {"parcelAreaM2": 2000, "taks": 0.35, "kaks": 1.2, "hmaxM": 15.5, "floorCount": 6},
    "/v1/nlp/parse": {
        "text": "İzmir Bornova'da 3 blok, her blok 8 kat, katta 4 daire, havuzlu lüks site, 2027 başı"
    },
}


def main(n: int = 200) -> None:
    t0 = time.perf_counter()
    with TestClient(app) as client:
        print(f"Servis açılışı (modellerin yüklenmesi dahil): {1000 * (time.perf_counter() - t0):.1f} ms")
        print("| Uç | Medyan (ms) | p95 (ms) |\n|---|---|---|")
        for path, body in REQUESTS.items():
            client.post(path, json=body)  # ısınma
            times = []
            for _ in range(n):
                s = time.perf_counter()
                assert client.post(path, json=body).status_code == 200
                times.append(1000 * (time.perf_counter() - s))
            p95 = statistics.quantiles(times, n=20)[18]
            print(f"| `{path}` | {statistics.median(times):.2f} | {p95:.2f} |")


if __name__ == "__main__":
    main()
