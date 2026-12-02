# Dataset documentation

## Identification

| Item | Information |
|---|---|
| Dataset name | Laptops Price Dataset |
| Distributor | Juan Merino |
| Kaggle page | [Laptops Price Dataset](https://www.kaggle.com/datasets/juanmerinobermejo/laptops-price-dataset) |
| Publication date | 2023-07-12 |
| Reported original collection source | PcComponentes, Spain |
| Collection source website | [PcComponentes](https://www.pccomponentes.com/) |
| Public CSV copy | [laptops.csv](https://raw.githubusercontent.com/alexeygrigorev/datasets/master/laptops.csv) |
| Related collection and cleaning project | [laptops-data-cleaning](https://github.com/juanmerino89/laptops-data-cleaning) |
| License reported in an external record | Apache License 2.0 ([license text](https://www.apache.org/licenses/LICENSE-2.0)) |
| Observations in the local source file | 2,160 |
| Original columns | 12 |

The Kaggle dataset description identifies PcComponentes in Spain as the
original collection source. The information above documents the supplied
dataset records and links; it does not establish that the local copy is
byte-for-byte identical to the public CSV copy.

## Price and time interpretation

The price unit is **not confirmed by an explicit currency declaration in the
local source file**. EUR is an estimate based on the reported source context,
not a verified property of every record. Prices are therefore described as
values in the source dataset's original units; this project does not convert
them to another currency.

The dataset publication date is not the date when its product prices were
collected. The exact price observation date or period has not been confirmed.
These observations must not be interpreted as current prices, live inventory,
or real-time offers. The project is research based on a historical public
dataset whose precise observation time is unknown.

## Provenance and redistribution limitations

An external record lists Apache License 2.0. The scope and applicability of
that license to the original retailer data, the public CSV copy, and
LaptopWorth-derived datasets, models, catalogs, and row-level results have not
been independently established. Confirm redistribution rights for each before
publishing or redistributing those materials.

The SHA-256 identity of the local `data/raw/laptops.csv` and the linked public
CSV copy has not been verified. Do not claim that they are identical.

## Use in LaptopWorth

LaptopWorth uses hardware specifications to study and estimate laptop prices,
and to explore specification-based comparisons and recommendations. Results
reflect the source data and its limitations; they do not represent current
market conditions, product quality guarantees, or measured gaming performance.
