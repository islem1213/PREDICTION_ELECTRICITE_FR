## Daily backtest (target: daily mean load, MW)

194 origins, one every 14 days, first forecast day 2019-01-07. Metrics over steps 1..H.


### Horizon 7 days

| Model                 |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |   Winkler 95 |
|:----------------------|-----------:|------------:|-------:|------------:|-----------:|-----------:|-------------:|
| LightGBM              |      2,370 |       3,571 |  0.698 |        4.31 |            |            |              |
| DHR-AutoARIMA         |      2,378 |       3,576 |  0.701 |        4.4  |      0.817 |      0.926 |       21,114 |
| AutoETS (weekly)      |      2,509 |       3,990 |  0.739 |        4.61 |      0.864 |      0.935 |       22,241 |
| MSTL + AutoETS        |      2,582 |       3,805 |  0.76  |        4.81 |      0.741 |      0.865 |       25,439 |
| Seasonal naive (7d)   |      3,369 |       4,973 |  0.992 |        6.11 |      0.831 |      0.924 |       29,309 |
| Seasonal naive (364d) |      3,901 |       5,507 |  1.148 |        7.17 |      0.852 |      0.94  |       30,457 |

### Horizon 30 days

| Model                 |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |   Winkler 95 |
|:----------------------|-----------:|------------:|-------:|------------:|-----------:|-----------:|-------------:|
| DHR-AutoARIMA         |      2,950 |       4,280 |  0.87  |        5.42 |      0.837 |      0.938 |       24,861 |
| LightGBM              |      3,204 |       4,688 |  0.944 |        5.76 |            |            |              |
| MSTL + AutoETS        |      3,456 |       4,902 |  1.018 |        6.4  |      0.837 |      0.93  |       29,282 |
| Seasonal naive (364d) |      3,971 |       5,651 |  1.17  |        7.29 |      0.838 |      0.939 |       31,406 |
| AutoETS (weekly)      |      4,120 |       6,049 |  1.214 |        7.5  |      0.893 |      0.963 |       31,601 |
| Seasonal naive (7d)   |      4,785 |       6,799 |  1.411 |        8.72 |      0.859 |      0.955 |       36,705 |

### Horizon 90 days

| Model                 |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |   Winkler 95 |
|:----------------------|-----------:|------------:|-------:|------------:|-----------:|-----------:|-------------:|
| DHR-AutoARIMA         |      3,088 |       4,326 |  0.912 |        5.74 |      0.849 |      0.95  |       24,223 |
| LightGBM              |      3,592 |       5,203 |  1.06  |        6.46 |            |            |              |
| MSTL + AutoETS        |      3,749 |       5,061 |  1.105 |        7.15 |      0.933 |      0.975 |       38,541 |
| Seasonal naive (364d) |      3,920 |       5,578 |  1.156 |        7.24 |      0.843 |      0.94  |       31,056 |
| AutoETS (weekly)      |      6,829 |       9,532 |  2.013 |       12.58 |      0.909 |      0.978 |       49,710 |
| Seasonal naive (7d)   |      7,344 |      10,038 |  2.166 |       13.61 |      0.878 |      0.981 |       50,816 |


### Diebold-Mariano (squared loss) against the best model per horizon

|   H | Reference     | Model                 |   DM |   p-value |
|----:|:--------------|:----------------------|-----:|----------:|
|   7 | LightGBM      | AutoETS (weekly)      | 1.82 |    0.0703 |
|   7 | LightGBM      | DHR-AutoARIMA         | 0.03 |    0.9741 |
|   7 | LightGBM      | MSTL + AutoETS        | 1.7  |    0.091  |
|   7 | LightGBM      | Seasonal naive (364d) | 5.79 |    0      |
|   7 | LightGBM      | Seasonal naive (7d)   | 5.91 |    0      |
|  30 | DHR-AutoARIMA | AutoETS (weekly)      | 5.72 |    0      |
|  30 | DHR-AutoARIMA | LightGBM              | 1.82 |    0.0704 |
|  30 | DHR-AutoARIMA | MSTL + AutoETS        | 3.18 |    0.0017 |
|  30 | DHR-AutoARIMA | Seasonal naive (364d) | 4.26 |    0      |
|  30 | DHR-AutoARIMA | Seasonal naive (7d)   | 7.34 |    0      |
|  90 | DHR-AutoARIMA | AutoETS (weekly)      | 8.2  |    0      |
|  90 | DHR-AutoARIMA | LightGBM              | 2.94 |    0.0037 |
|  90 | DHR-AutoARIMA | MSTL + AutoETS        | 2.87 |    0.0045 |
|  90 | DHR-AutoARIMA | Seasonal naive (364d) | 4.45 |    0      |
|  90 | DHR-AutoARIMA | Seasonal naive (7d)   | 8.39 |    0      |

## Monthly backtest (target: monthly energy, GWh)

81 origins (cutoffs 2018-12 to 2025-08), 12-month horizon. Thermosensitive experts are evaluated with realised weather (conditional) and with climatological normals (ex ante).


### Steps 1..1

| Model                                     |   MAE (GWh) |   RMSE (GWh) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |
|:------------------------------------------|------------:|-------------:|-------:|------------:|-----------:|-----------:|
| GAM daily (aggregated) [realised weather] |         761 |        1,087 |  0.377 |        2.08 |            |            |
| Hybrid HDD + GBM [realised weather]       |         770 |        1,063 |  0.38  |        2.09 |            |            |
| Regression HDD + AR(1) [realised weather] |         777 |        1,130 |  0.382 |        2.1  |            |            |
| GAM monthly [realised weather]            |         834 |        1,171 |  0.413 |        2.29 |            |            |
| Regression HDD [realised weather]         |         886 |        1,237 |  0.436 |        2.39 |            |            |
| AutoARIMA                                 |       1,260 |        1,798 |  0.621 |        3.25 |      0.84  |      0.938 |
| GBM monthly [realised weather]            |       1,310 |        1,741 |  0.646 |        3.41 |            |            |
| GAM monthly [normal weather]              |       1,362 |        1,847 |  0.673 |        3.54 |            |            |
| GAM daily (aggregated) [normal weather]   |       1,371 |        1,811 |  0.676 |        3.59 |            |            |
| AutoETS                                   |       1,380 |        1,923 |  0.682 |        3.55 |      0.852 |      0.938 |
| Hybrid HDD + GBM [normal weather]         |       1,386 |        1,884 |  0.684 |        3.64 |            |            |
| Regression HDD + AR(1) [normal weather]   |       1,483 |        2,002 |  0.732 |        3.87 |            |            |
| Regression HDD [normal weather]           |       1,526 |        2,030 |  0.754 |        4    |            |            |
| Seasonal naive (12m)                      |       1,796 |        2,567 |  0.883 |        4.6  |      0.827 |      0.951 |
| GBM monthly [normal weather]              |       1,823 |        2,406 |  0.901 |        4.65 |            |            |

### Steps 1..12

| Model                                     |   MAE (GWh) |   RMSE (GWh) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |
|:------------------------------------------|------------:|-------------:|-------:|------------:|-----------:|-----------:|
| Hybrid HDD + GBM [realised weather]       |         838 |        1,149 |  0.414 |        2.29 |            |            |
| GAM daily (aggregated) [realised weather] |         905 |        1,225 |  0.447 |        2.48 |            |            |
| Regression HDD + AR(1) [realised weather] |         937 |        1,308 |  0.462 |        2.54 |            |            |
| Regression HDD [realised weather]         |         949 |        1,320 |  0.468 |        2.57 |            |            |
| GAM monthly [realised weather]            |         956 |        1,311 |  0.472 |        2.62 |            |            |
| GBM monthly [realised weather]            |       1,332 |        1,771 |  0.656 |        3.45 |            |            |
| Hybrid HDD + GBM [normal weather]         |       1,422 |        1,942 |  0.7   |        3.75 |            |            |
| GAM daily (aggregated) [normal weather]   |       1,433 |        1,904 |  0.705 |        3.78 |            |            |
| GAM monthly [normal weather]              |       1,446 |        1,948 |  0.712 |        3.79 |            |            |
| AutoARIMA                                 |       1,450 |        2,001 |  0.711 |        3.74 |      0.812 |      0.925 |
| AutoETS                                   |       1,507 |        2,071 |  0.741 |        3.91 |      0.771 |      0.892 |
| Regression HDD + AR(1) [normal weather]   |       1,592 |        2,099 |  0.785 |        4.2  |            |            |
| Regression HDD [normal weather]           |       1,599 |        2,104 |  0.789 |        4.22 |            |            |
| Seasonal naive (12m)                      |       1,661 |        2,386 |  0.816 |        4.33 |      0.858 |      0.961 |
| GBM monthly [normal weather]              |       1,934 |        2,596 |  0.951 |        4.9  |            |            |

## By period (sMAPE %, daily horizon 30 days / monthly steps 1..12)


### Daily

| model                 |   pre_covid |   covid |   pre_crisis |   energy_crisis |   post_crisis |
|:----------------------|------------:|--------:|-------------:|----------------:|--------------:|
| LightGBM              |        5.08 |    6.9  |         4.85 |            6.49 |          5.51 |
| DHR-AutoARIMA         |        5.3  |    5.87 |         4.62 |            6.51 |          5.03 |
| MSTL + AutoETS        |        5.48 |    7.36 |         5.45 |            6.59 |          6.66 |
| Seasonal naive (364d) |        6.94 |    9.62 |         6.08 |            7.88 |          6.45 |
| AutoETS (weekly)      |        7.05 |    7.64 |         7.32 |            8.87 |          6.99 |
| Seasonal naive (7d)   |        8.12 |    8.81 |         8.48 |            9.91 |          8.43 |

### Monthly

| model                                     |   pre_covid |   covid |   pre_crisis |   energy_crisis |   post_crisis |
|:------------------------------------------|------------:|--------:|-------------:|----------------:|--------------:|
| GAM daily (aggregated) [realised weather] |        0.98 |    3.46 |         2.11 |            3.04 |          2.23 |
| Hybrid HDD + GBM [realised weather]       |        1.18 |    3.85 |         1.46 |            2.53 |          2    |
| GAM monthly [realised weather]            |        1.52 |    3.74 |         2.18 |            3.15 |          2.22 |
| Regression HDD + AR(1) [realised weather] |        1.63 |    4.28 |         1.55 |            2.57 |          2.27 |
| Regression HDD [realised weather]         |        1.63 |    4.32 |         1.56 |            2.61 |          2.31 |
| GBM monthly [realised weather]            |        2.68 |    4.94 |         1.72 |            5.12 |          2.7  |
| Hybrid HDD + GBM [normal weather]         |        3.15 |    5.67 |         2.54 |            4.11 |          3.22 |
| Regression HDD [normal weather]           |        3.34 |    5.92 |         3.14 |            4.05 |          4.16 |
| Regression HDD + AR(1) [normal weather]   |        3.35 |    5.95 |         3.12 |            4    |          4.12 |
| GAM daily (aggregated) [normal weather]   |        3.42 |    5.48 |         2.81 |            4.12 |          3.19 |
| Seasonal naive (12m)                      |        3.49 |    7.47 |         2.59 |            5.93 |          2.65 |
| GAM monthly [normal weather]              |        3.81 |    5.52 |         2.38 |            4.59 |          2.99 |
| AutoETS                                   |        3.86 |    5.83 |         2.44 |            5.01 |          2.88 |
| AutoARIMA                                 |        4.43 |    5.24 |         2.32 |            4.93 |          2.63 |
| GBM monthly [normal weather]              |        5.41 |    5.99 |         2.4  |            7.21 |          4    |
