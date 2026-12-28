# Dataset

**Most Streamed Spotify Songs 2023** by Nidula Elgiriyewithana, Kaggle, version 1, 26 August 2023. [DOI 10.34740/KAGGLE/DSV/6367938](https://doi.org/10.34740/KAGGLE/DSV/6367938)

The file is not included in this repository. Kaggle lists its licence as "Other (specified in description)", but the description contains no licence terms.

## Get the file

```bash
uv run spotify-streams download
```

This saves `data/spotify-2023.csv` and checks that it is the version used here. No Kaggle account was needed when this was tested on 28 December 2026.

To do it by hand, download the file from the [dataset page](https://www.kaggle.com/datasets/nelgiriyewithana/top-spotify-songs-2023), unzip it and place `spotify-2023.csv` in this folder. Its SHA-256 checksum is:

```
26fd1292465877c24a9f5bfc6bf933c0715356a9c7d3197f2c4bc8b1a668a215
```

The [data report](../docs/reports/01-data-and-licensing.md) describes the columns, quality problems and licensing questions.
