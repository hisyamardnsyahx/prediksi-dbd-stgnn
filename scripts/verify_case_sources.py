import io

import pandas as pd
import requests


CKAN_PACKAGE_SHOW = "https://data.jatengprov.go.id/api/3/action/package_show"

CASE_RESOURCES = [
    {
        "period": "2024Q1",
        "package": "jumlah-kasus-baru-dbd-menurut-kabupaten-kota-th-2024-tw-1-di-provinsi-jawa-tengah",
    },
    {
        "period": "2024Q2",
        "package": "jumlah-kasus-dbd-menurut-kabupaten-kota-th-2024-triwulan-2-di-provinsi-jawa-tengah",
    },
    {
        "period": "2025Q1",
        "package": "jumlah-kasus-dbd-menurut-kabupaten-kota-tahun-2025-triwulan-1-di-provinsi-jawa-tengah",
    },
    {
        "period": "2025Q2",
        "package": "jumlah-kasus-dbd-triwulan-2-2025",
    },
]


def parse_csv(content):
    text = content.decode("utf-8", errors="replace")
    for opts in [
        {"sep": ";", "skiprows": 1, "header": None},
        {"sep": ",", "skiprows": 1, "header": None},
        {"sep": ";", "skiprows": 1},
        {"sep": ";", "skiprows": 0},
        {"sep": ",", "skiprows": 0},
        {"sep": ",", "skiprows": 1},
    ]:
        try:
            df = pd.read_csv(io.StringIO(text), **opts).dropna(axis=1, how="all")
            if df.shape[1] >= 2:
                return df
        except Exception:
            pass
    raise RuntimeError("cannot parse csv")


rows = []
for item in CASE_RESOURCES:
    meta = requests.get(CKAN_PACKAGE_SHOW, params={"id": item["package"]}, timeout=60)
    meta.raise_for_status()
    payload = meta.json()
    assert payload["success"], payload
    resource = payload["result"]["resources"][0]
    data = requests.get(resource["url"], timeout=60)
    data.raise_for_status()
    df = parse_csv(data.content)
    rows.append(
        {
            "period": item["period"],
            "package": item["package"],
            "resource_id": resource["id"],
            "status_code": data.status_code,
            "rows": len(df),
            "columns": list(df.columns),
            "url": resource["url"],
        }
    )

print(pd.DataFrame(rows).to_string(index=False))
