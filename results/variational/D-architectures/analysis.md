# Fase D: análisis por partición de las arquitecturas

Generado por `experiments/analyze_architectures.py` a partir de los JSON; no editar a mano.

- Particiones con huellas comprobadas entre arquitecturas: 20.
- Hiperparámetros por bloque y arquitectura: `primary/qibo`: beta1=0.9, beta2=0.999, epsilon=1e-08, learning_rate=0.8; `primary/v1`: beta1=0.9, beta2=0.999, epsilon=1e-08, learning_rate=0.1; `primary/v1-param-pool`: beta1=0.9, beta2=0.999, epsilon=1e-08, learning_rate=0.2; `secondary/qibo`: grid_points=2048; `secondary/v1`: grid_points=2048; `secondary/v1-param-pool`: grid_points=2048.
- Revisiones de Git: `qibo`: 0d0abbb, 1519dbd, 68f4a4e, 8e6c03f, 92be3ca, e8e32cd; `v1`: 92be3ca, bc877bd; `v1-param-pool`: 0d0abbb, 1519dbd, 92be3ca, c65ec3b, e8e32cd.

- Comprobación con la fase C (`v1` secuencial, patience 10 frente a la reconstrucción): 320 entrenamientos comparados, 0 discrepancias.

## Bloque primary: Adam, 100 pasos

### Diseño

| Dataset | Arquitectura | Cod. | Particiones | Entrenamientos |
|---|---|---|---|---|
| breast-cancer | `v1` | angle | 10 | 80 |
| breast-cancer | `v1` | phase | 10 | 80 |
| breast-cancer | `v1-param-pool` | angle | 10 | 80 |
| breast-cancer | `v1-param-pool` | phase | 10 | 80 |
| breast-cancer | `qibo` | angle | 10 | 80 |
| breast-cancer | `qibo` | phase | 10 | 80 |
| iris | `v1` | angle | 10 | 80 |
| iris | `v1` | phase | 10 | 80 |
| iris | `v1-param-pool` | angle | 10 | 80 |
| iris | `v1-param-pool` | phase | 10 | 80 |
| iris | `qibo` | angle | 10 | 80 |
| iris | `qibo` | phase | 10 | 80 |

### Resumen por arquitectura (media ± sd sobre particiones)

| Dataset | Arquitectura | Cod. | Accuracy test | IC95 % | Acc. balanceada | F1 | MSE test | Mejor val. loss | Circuitos al checkpoint | Circuitos totales | Pasos | Tiempo (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breast-cancer | `v1` | angle | 0,911 ± 0,022 | [0,900, 0,925] | 0,882 ± 0,029 | 0,934 ± 0,016 | 0,426 ± 0,032 | 0,431 ± 0,041 | 630 760 | 1 313 400 | 100 | 36 |
| breast-cancer | `v1` | phase | 0,874 ± 0,049 | [0,846, 0,903] | 0,843 ± 0,059 | 0,906 ± 0,036 | 0,439 ± 0,057 | 0,457 ± 0,098 | 702 341 | 1 313 400 | 100 | 41 |
| breast-cancer | `v1-param-pool` | angle | 0,923 ± 0,020 | [0,911, 0,936] | 0,897 ± 0,027 | 0,942 ± 0,015 | 0,403 ± 0,031 | 0,404 ± 0,031 | 1 544 932 | 2 029 800 | 100 | 108 |
| breast-cancer | `v1-param-pool` | phase | 0,931 ± 0,021 | [0,919, 0,943] | 0,913 ± 0,025 | 0,947 ± 0,016 | 0,278 ± 0,028 | 0,282 ± 0,031 | 1 555 081 | 2 029 800 | 100 | 121 |
| breast-cancer | `qibo` | angle | 0,927 ± 0,019 | [0,917, 0,940] | 0,904 ± 0,024 | 0,945 ± 0,014 | 0,405 ± 0,031 | 0,405 ± 0,028 | 6 616 949 | 8 159 000 | 100 | 1 877 |
| breast-cancer | `qibo` | phase | 0,937 ± 0,016 | [0,927, 0,946] | 0,921 ± 0,021 | 0,951 ± 0,012 | 0,251 ± 0,029 | 0,249 ± 0,043 | 6 622 048 | 8 159 000 | 100 | 1 926 |
| iris | `v1` | angle | 0,903 ± 0,075 | [0,857, 0,944] | 0,906 ± 0,069 | 0,889 ± 0,090 | 0,408 ± 0,136 | 0,359 ± 0,124 | 123 498 | 231 000 | 100 | 5 |
| iris | `v1` | phase | 0,855 ± 0,134 | [0,770, 0,927] | 0,855 ± 0,132 | 0,845 ± 0,139 | 0,595 ± 0,202 | 0,590 ± 0,126 | 64 969 | 231 000 | 100 | 6 |
| iris | `v1-param-pool` | angle | 0,997 ± 0,008 | [0,992, 1,000] | 0,997 ± 0,008 | 0,998 ± 0,007 | 0,085 ± 0,036 | 0,058 ± 0,013 | 287 831 | 357 000 | 100 | 10 |
| iris | `v1-param-pool` | phase | 0,924 ± 0,053 | [0,889, 0,951] | 0,925 ± 0,051 | 0,920 ± 0,053 | 0,356 ± 0,111 | 0,313 ± 0,037 | 198 135 | 357 000 | 100 | 11 |
| iris | `qibo` | angle | 1,000 ± 0,000 | [1,000, 1,000] | 1,000 ± 0,000 | 1,000 ± 0,000 | 0,021 ± 0,011 | 0,015 ± 0,007 | 1 329 348 | 1 435 000 | 100 | 336 |
| iris | `qibo` | phase | 0,994 ± 0,009 | [0,988, 0,999] | 0,994 ± 0,009 | 0,994 ± 0,010 | 0,080 ± 0,030 | 0,068 ± 0,026 | 1 087 371 | 1 435 000 | 100 | 345 |

### Comparaciones entre arquitecturas (accuracy de test; Holm dentro de cada dataset)

| Dataset | Cod. | Comparación | Diferencia media | IC95 % | Particiones +/− | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|
| breast-cancer | angle | `v1-param-pool` − `v1` | +0,011 | [+0,005, +0,018] | 8/2 | 0,010 | 0,029 |
| breast-cancer | angle | `qibo` − `v1` | +0,016 | [+0,010, +0,022] | 9/1 | 0,004 | 0,016 |
| breast-cancer | angle | `qibo` − `v1-param-pool` | +0,005 | [-0,000, +0,010] | 6/3 | 0,184 | 0,367 |
| breast-cancer | phase | `v1-param-pool` − `v1` | +0,057 | [+0,035, +0,079] | 10/0 | 0,002 | 0,012 |
| breast-cancer | phase | `qibo` − `v1` | +0,063 | [+0,037, +0,089] | 10/0 | 0,002 | 0,012 |
| breast-cancer | phase | `qibo` − `v1-param-pool` | +0,006 | [-0,000, +0,013] | 6/4 | 0,244 | 0,367 |
| iris | angle | `v1-param-pool` − `v1` | +0,095 | [+0,053, +0,142] | 9/0 | 0,004 | 0,020 |
| iris | angle | `qibo` − `v1` | +0,097 | [+0,056, +0,143] | 9/0 | 0,004 | 0,020 |
| iris | angle | `qibo` − `v1-param-pool` | +0,002 | [+0,000, +0,007] | 1/0 | 1,000 | 1,000 |
| iris | phase | `v1-param-pool` − `v1` | +0,069 | [+0,019, +0,125] | 8/2 | 0,031 | 0,062 |
| iris | phase | `qibo` − `v1` | +0,139 | [+0,067, +0,223] | 9/1 | 0,004 | 0,020 |
| iris | phase | `qibo` − `v1-param-pool` | +0,070 | [+0,042, +0,103] | 10/0 | 0,002 | 0,012 |

### Métricas secundarias de las comparaciones (diferencia media e IC95 %, sin corrección)

| Dataset | Cod. | Comparación | Acc. balanceada | MSE test | Mejor val. loss | Circuitos totales |
|---|---|---|---|---|---|---|
| breast-cancer | angle | `v1-param-pool` − `v1` | +0,015 [+0,008, +0,023] | -0,022 [-0,025, -0,019] | -0,027 [-0,034, -0,019] | 716 400 |
| breast-cancer | angle | `qibo` − `v1` | +0,022 [+0,014, +0,029] | -0,020 [-0,026, -0,014] | -0,026 [-0,037, -0,016] | 6 845 600 |
| breast-cancer | angle | `qibo` − `v1-param-pool` | +0,007 [+0,000, +0,014] | +0,002 [-0,004, +0,008] | +0,001 [-0,004, +0,006] | 6 129 200 |
| breast-cancer | phase | `v1-param-pool` − `v1` | +0,070 [+0,044, +0,096] | -0,161 [-0,199, -0,123] | -0,174 [-0,225, -0,130] | 716 400 |
| breast-cancer | phase | `qibo` − `v1` | +0,078 [+0,047, +0,108] | -0,187 [-0,223, -0,151] | -0,208 [-0,260, -0,166] | 6 845 600 |
| breast-cancer | phase | `qibo` − `v1-param-pool` | +0,008 [+0,001, +0,015] | -0,026 [-0,033, -0,020] | -0,034 [-0,044, -0,024] | 6 129 200 |
| iris | angle | `v1-param-pool` − `v1` | +0,091 [+0,052, +0,134] | -0,323 [-0,392, -0,260] | -0,301 [-0,373, -0,237] | 126 000 |
| iris | angle | `qibo` − `v1` | +0,094 [+0,055, +0,136] | -0,387 [-0,466, -0,314] | -0,344 [-0,418, -0,277] | 1 204 000 |
| iris | angle | `qibo` − `v1-param-pool` | +0,003 [+0,000, +0,008] | -0,064 [-0,081, -0,050] | -0,043 [-0,047, -0,039] | 1 078 000 |
| iris | phase | `v1-param-pool` − `v1` | +0,069 [+0,019, +0,125] | -0,239 [-0,308, -0,174] | -0,276 [-0,347, -0,214] | 126 000 |
| iris | phase | `qibo` − `v1` | +0,139 [+0,068, +0,221] | -0,514 [-0,642, -0,411] | -0,521 [-0,606, -0,446] | 1 204 000 |
| iris | phase | `qibo` − `v1-param-pool` | +0,069 [+0,043, +0,101] | -0,276 [-0,342, -0,225] | -0,245 [-0,269, -0,217] | 1 078 000 |

### Frente a las referencias clásicas (accuracy de test por partición)

| Dataset | Arquitectura | Cod. | QCNN − logística | IC95 % | Particiones que alcanzan la logística | Logística | Mayoritaria |
|---|---|---|---|---|---|---|---|
| breast-cancer | `v1` | angle | -0,026 | [-0,033, -0,019] | 0/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `v1` | phase | -0,063 | [-0,090, -0,038] | 1/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `v1-param-pool` | angle | -0,015 | [-0,024, -0,007] | 2/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `v1-param-pool` | phase | -0,007 | [-0,015, +0,003] | 3/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `qibo` | angle | -0,010 | [-0,017, -0,004] | 3/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `qibo` | phase | -0,001 | [-0,008, +0,007] | 5/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| iris | `v1` | angle | -0,097 | [-0,143, -0,056] | 1/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `v1` | phase | -0,145 | [-0,230, -0,073] | 1/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `v1-param-pool` | angle | -0,002 | [-0,007, +0,000] | 9/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `v1-param-pool` | phase | -0,076 | [-0,111, -0,049] | 0/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `qibo` | angle | +0,000 | [+0,000, +0,000] | 10/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `qibo` | phase | -0,006 | [-0,012, -0,001] | 6/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |

## Bloque secondary: Secuencial, patience 10

### Diseño

| Dataset | Arquitectura | Cod. | Particiones | Entrenamientos |
|---|---|---|---|---|
| breast-cancer | `v1` | angle | 10 | 80 |
| breast-cancer | `v1` | phase | 10 | 80 |
| breast-cancer | `v1-param-pool` | angle | 10 | 80 |
| breast-cancer | `v1-param-pool` | phase | 10 | 80 |
| breast-cancer | `qibo` | angle | 10 | 80 |
| breast-cancer | `qibo` | phase | 10 | 80 |
| iris | `v1` | angle | 10 | 80 |
| iris | `v1` | phase | 10 | 80 |
| iris | `v1-param-pool` | angle | 10 | 80 |
| iris | `v1-param-pool` | phase | 10 | 80 |
| iris | `qibo` | angle | 10 | 80 |
| iris | `qibo` | phase | 10 | 80 |

### Resumen por arquitectura (media ± sd sobre particiones)

| Dataset | Arquitectura | Cod. | Accuracy test | IC95 % | Acc. balanceada | F1 | MSE test | Mejor val. loss | Circuitos al checkpoint | Circuitos totales | Pasos | Tiempo (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breast-cancer | `v1` | angle | 0,909 ± 0,023 | [0,897, 0,924] | 0,881 ± 0,031 | 0,932 ± 0,017 | 0,425 ± 0,033 | 0,433 ± 0,041 | 142 086 | 301 286 | 19 | 9 |
| breast-cancer | `v1` | phase | 0,874 ± 0,046 | [0,848, 0,902] | 0,843 ± 0,056 | 0,906 ± 0,034 | 0,435 ± 0,056 | 0,455 ± 0,096 | 62 088 | 221 288 | 14 | 7 |
| breast-cancer | `v1-param-pool` | angle | 0,921 ± 0,021 | [0,909, 0,934] | 0,894 ± 0,028 | 0,941 ± 0,015 | 0,409 ± 0,035 | 0,408 ± 0,032 | 1 141 265 | 1 342 066 | 54 | 37 |
| breast-cancer | `v1-param-pool` | phase | 0,929 ± 0,018 | [0,918, 0,940] | 0,911 ± 0,023 | 0,945 ± 0,014 | 0,290 ± 0,022 | 0,296 ± 0,038 | 910 853 | 1 149 593 | 47 | 33 |
| breast-cancer | `qibo` | angle | 0,927 ± 0,017 | [0,917, 0,937] | 0,902 ± 0,022 | 0,945 ± 0,012 | 0,404 ± 0,028 | 0,406 ± 0,027 | 7 739 627 | 8 165 527 | 83 | 1 114 |
| breast-cancer | `qibo` | phase | 0,929 ± 0,015 | [0,920, 0,938] | 0,909 ± 0,020 | 0,946 ± 0,011 | 0,301 ± 0,040 | 0,286 ± 0,031 | 6 121 698 | 6 791 144 | 69 | 944 |
| iris | `v1` | angle | 0,927 ± 0,059 | [0,892, 0,962] | 0,930 ± 0,056 | 0,922 ± 0,066 | 0,373 ± 0,101 | 0,339 ± 0,099 | 14 315 | 42 315 | 15 | 1 |
| iris | `v1` | phase | 0,838 ± 0,136 | [0,754, 0,912] | 0,839 ± 0,133 | 0,825 ± 0,142 | 0,585 ± 0,216 | 0,608 ± 0,170 | 10 395 | 38 395 | 14 | 1 |
| iris | `v1-param-pool` | angle | 0,998 ± 0,005 | [0,995, 1,000] | 0,998 ± 0,006 | 0,999 ± 0,005 | 0,051 ± 0,028 | 0,037 ± 0,016 | 221 340 | 256 114 | 59 | 7 |
| iris | `v1-param-pool` | phase | 0,944 ± 0,053 | [0,909, 0,970] | 0,945 ± 0,052 | 0,944 ± 0,052 | 0,354 ± 0,113 | 0,342 ± 0,075 | 78 120 | 121 520 | 28 | 3 |
| iris | `qibo` | angle | 1,000 ± 0,000 | [1,000, 1,000] | 1,000 ± 0,000 | 1,000 ± 0,000 | 0,015 ± 0,008 | 0,013 ± 0,006 | 1 290 208 | 1 369 205 | 80 | 161 |
| iris | `qibo` | phase | 0,995 ± 0,016 | [0,985, 1,000] | 0,995 ± 0,017 | 0,994 ± 0,018 | 0,069 ± 0,024 | 0,059 ± 0,024 | 968 625 | 1 087 443 | 63 | 129 |

### Comparaciones entre arquitecturas (accuracy de test; Holm dentro de cada dataset)

| Dataset | Cod. | Comparación | Diferencia media | IC95 % | Particiones +/− | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|
| breast-cancer | angle | `v1-param-pool` − `v1` | +0,012 | [+0,005, +0,018] | 7/3 | 0,025 | 0,076 |
| breast-cancer | angle | `qibo` − `v1` | +0,018 | [+0,009, +0,025] | 8/2 | 0,010 | 0,039 |
| breast-cancer | angle | `qibo` − `v1-param-pool` | +0,006 | [+0,000, +0,012] | 6/4 | 0,078 | 0,156 |
| breast-cancer | phase | `v1-param-pool` − `v1` | +0,055 | [+0,033, +0,076] | 10/0 | 0,002 | 0,012 |
| breast-cancer | phase | `qibo` − `v1` | +0,055 | [+0,031, +0,079] | 10/0 | 0,002 | 0,012 |
| breast-cancer | phase | `qibo` − `v1-param-pool` | -0,000 | [-0,009, +0,009] | 5/5 | 0,922 | 0,922 |
| iris | angle | `v1-param-pool` − `v1` | +0,071 | [+0,037, +0,106] | 8/0 | 0,008 | 0,031 |
| iris | angle | `qibo` − `v1` | +0,072 | [+0,038, +0,107] | 8/0 | 0,008 | 0,031 |
| iris | angle | `qibo` − `v1-param-pool` | +0,002 | [+0,000, +0,005] | 1/0 | 1,000 | 1,000 |
| iris | phase | `v1-param-pool` − `v1` | +0,106 | [+0,052, +0,163] | 9/1 | 0,006 | 0,029 |
| iris | phase | `qibo` − `v1` | +0,157 | [+0,080, +0,243] | 10/0 | 0,002 | 0,012 |
| iris | phase | `qibo` − `v1-param-pool` | +0,051 | [+0,019, +0,088] | 9/1 | 0,014 | 0,031 |

### Métricas secundarias de las comparaciones (diferencia media e IC95 %, sin corrección)

| Dataset | Cod. | Comparación | Acc. balanceada | MSE test | Mejor val. loss | Circuitos totales |
|---|---|---|---|---|---|---|
| breast-cancer | angle | `v1-param-pool` − `v1` | +0,013 [+0,005, +0,021] | -0,016 [-0,021, -0,011] | -0,024 [-0,031, -0,017] | 1 040 780 |
| breast-cancer | angle | `qibo` − `v1` | +0,021 [+0,010, +0,031] | -0,021 [-0,029, -0,012] | -0,027 [-0,037, -0,016] | 7 864 241 |
| breast-cancer | angle | `qibo` − `v1-param-pool` | +0,008 [+0,000, +0,016] | -0,005 [-0,015, +0,005] | -0,003 [-0,009, +0,004] | 6 823 461 |
| breast-cancer | phase | `v1-param-pool` − `v1` | +0,068 [+0,041, +0,095] | -0,145 [-0,177, -0,113] | -0,159 [-0,207, -0,120] | 928 305 |
| breast-cancer | phase | `qibo` − `v1` | +0,067 [+0,039, +0,095] | -0,134 [-0,171, -0,097] | -0,170 [-0,223, -0,121] | 6 569 856 |
| breast-cancer | phase | `qibo` − `v1-param-pool` | -0,002 [-0,012, +0,008] | +0,011 [-0,010, +0,032] | -0,011 [-0,027, +0,008] | 5 641 550 |
| iris | angle | `v1-param-pool` − `v1` | +0,068 [+0,036, +0,101] | -0,321 [-0,372, -0,274] | -0,302 [-0,359, -0,249] | 213 799 |
| iris | angle | `qibo` − `v1` | +0,070 [+0,037, +0,102] | -0,357 [-0,415, -0,302] | -0,326 [-0,385, -0,271] | 1 326 890 |
| iris | angle | `qibo` − `v1-param-pool` | +0,002 [+0,000, +0,005] | -0,036 [-0,051, -0,022] | -0,024 [-0,031, -0,016] | 1 113 091 |
| iris | phase | `v1-param-pool` − `v1` | +0,106 [+0,052, +0,163] | -0,231 [-0,304, -0,161] | -0,266 [-0,342, -0,195] | 83 125 |
| iris | phase | `qibo` − `v1` | +0,155 [+0,080, +0,240] | -0,516 [-0,649, -0,397] | -0,550 [-0,665, -0,450] | 1 049 048 |
| iris | phase | `qibo` − `v1-param-pool` | +0,050 [+0,018, +0,087] | -0,285 [-0,356, -0,229] | -0,283 [-0,338, -0,232] | 965 923 |

### Frente a las referencias clásicas (accuracy de test por partición)

| Dataset | Arquitectura | Cod. | QCNN − logística | IC95 % | Particiones que alcanzan la logística | Logística | Mayoritaria |
|---|---|---|---|---|---|---|---|
| breast-cancer | `v1` | angle | -0,028 | [-0,039, -0,019] | 1/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `v1` | phase | -0,063 | [-0,088, -0,039] | 1/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `v1-param-pool` | angle | -0,017 | [-0,027, -0,008] | 0/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `v1-param-pool` | phase | -0,009 | [-0,016, -0,000] | 3/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `qibo` | angle | -0,011 | [-0,019, -0,004] | 1/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| breast-cancer | `qibo` | phase | -0,009 | [-0,019, +0,001] | 3/10 | 0,937 ± 0,018 | 0,628 ± 0,000 |
| iris | `v1` | angle | -0,072 | [-0,107, -0,038] | 2/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `v1` | phase | -0,162 | [-0,246, -0,087] | 0/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `v1-param-pool` | angle | -0,002 | [-0,005, +0,000] | 9/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `v1-param-pool` | phase | -0,056 | [-0,091, -0,030] | 0/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `qibo` | angle | +0,000 | [+0,000, +0,000] | 10/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
| iris | `qibo` | phase | -0,005 | [-0,015, +0,000] | 9/10 | 1,000 ± 0,000 | 0,500 ± 0,035 |
