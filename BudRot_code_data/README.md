# Pudrición del cogollo en palma de aceite: código y base de datos

Código en Python y datos del manuscrito *"Temporal, spatial and spatiotemporal dynamics of oil palm bud rot in contrasting genotypes and localities"* (Ramírez-Gil, Rivera-Lozano y Tapiero). Estudio de 36 evaluaciones mensuales (septiembre de 2011 a agosto de 2014) en Tenera e híbrido OxG, en Tumaco (hot spot) y Villavicencio (cold spot).

## Estructura

```
BudRot_code_data/
├── README.md
├── requirements.txt
├── data/
│   ├── BudRot_database_organized.xlsx   ← base de datos organizada (empezar aquí)
│   ├── organized_csv/                   ← las mismas hojas en CSV
│   ├── raw/                             ← archivos Excel originales, sin modificar
│   └── processed/                       ← datos depurados y resultados intermedios (csv, npy, pkl)
├── code/                                ← scripts numerados en orden de ejecución
└── results/
    ├── tables/                          ← tablas de resultados (csv)
    └── figures/main, figures/supplementary
```

## Base de datos organizada (`data/BudRot_database_organized.xlsx`)

| Hoja | Contenido | Filas |
|---|---|---|
| README_dictionary | Diccionario de todas las variables | — |
| palms | Una fila por palma: localidad, genotipo, progenie, repetición, coordenadas (UTM y lat/lon), estado de la coordenada, mes del primer síntoma, clase máxima, meses con síntomas, recaída y AUDPS por palma | 3,009 |
| severity_wide | Clase de severidad (0–6) de cada palma en cada uno de los 36 meses | 3,009 |
| severity_long | Lo mismo en formato largo (palma × mes), solo palmas que enfermaron | 7,956 |
| units_monthly | Por unidad epidémica y mes: casos nuevos y acumulados, incidencia acumulada, prevalencia, índice de severidad, índice de severidad acumulado, AUDPS acumulado y palmas erradicadas | 144 |
| units_summary | Resumen de los 36 meses por unidad epidémica | 4 |
| climate_monthly | Temperatura, humedad relativa y lluvia mensual por sitio | 72 |

Notas:
- Clase 0 = sin síntomas; 1–6 = escala de severidad de Martínez et al. (2008).
- Coordenadas: WGS84/UTM 17N (EPSG:32617) en Tumaco y 18N (EPSG:32618) en Villavicencio. Solo las palmas enfermas tenían GPS; 190 de 221 quedaron con coordenada verificada (columna `coord_status`).
- Progenie y repetición se conservan como estaban en el archivo original (solo registradas para las palmas enfermas).
- Clima: valores de las estaciones de cada sitio. La lluvia de Villavicencio se interpretó como mm/día y se convirtió a mm/mes (se conserva el valor original). En Tumaco falta enero de 2014.

## Instalación

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Probado con Python 3.13. Las figuras usan Liberation Sans o Arial; si ninguna está instalada, se usa DejaVu Sans.

## Ejecución

```bash
cd code
python run_all.py             # todo el análisis y las figuras (unos 3 minutos)
python run_all.py --figures   # solo las figuras, a partir de los resultados guardados
```

También se puede correr cada script por separado, en este orden. Todas las rutas se definen en `code/config.py`, así que la carpeta puede moverse a cualquier lugar.

| Script | Qué hace | Salidas principales |
|---|---|---|
| s01_prepare_data.py | Lee la hoja `basedatostesis`, construye la matriz de severidad palma × mes, cruza las coordenadas con las cadenas GPS intactas de los archivos anteriores y extrae las erradicaciones mensuales | processed/palms_feat.csv, S.npy, eradication_monthly.csv |
| s02_repair_coordinates.py | Repara cadenas GPS que perdieron los ceros y descarta puntos implausibles (> 400 m de la plantación) o aislados (> 100 m de cualquier otro caso) | processed/palms_feat.csv |
| s03_temporal_models.py | Variables de intensidad, ajuste de modelos exponencial, monomolecular, logístico y Gompertz (AICc, pesos de Akaike) y tasas por fase | tables/growth_models_3vars.csv, phase_rates.csv |
| s00_build_organized_database.py | Construye la base de datos organizada (Excel y CSV) | data/BudRot_database_organized.xlsx |
| s04_planting_lattice.py | Retícula virtual de siembra (9 m, tresbolillo) y cuadrantes de 3 × 3 palmas | processed/lattice.pkl |
| s05_spatial_incidence.py | Funciones L, F y G con envolventes por re-etiquetado aleatorio; binomial vs. beta-binomial (D, θ, C(α)); por año, total y mes a mes | tables/spatial_incidence_KFG_bb.csv |
| s06_geostatistics_severity.py | Semivariogramas de ln(1 + AUDPS), ajuste de modelos, relación pepita/meseta y kriging ordinario | tables/geostat_severity.csv |
| s07_knox_test.py | Prueba de Knox de interacción espacio-tiempo | tables/knox.csv |
| s08_bayes_endemic_epidemic.py | Modelos bayesianos endémico–epidémicos (NumPyro, NUTS) y comparación por WAIC | processed/bayes2.pkl |
| s09_bayes_derived.py | Razones de tasas, proporción de casos secundarios, R y verificación predictiva | tables/bayes_derived.csv |
| s10_bayes_severity.py | Modelo ordinal bayesiano de la severidad máxima | tables/bayes_severity.csv |
| s11_simulation.py | Simulación de los meses 37–60: escenario base vs. erradicación (clase ≥ 3) | tables/simulation_summary.csv |
| s12_tables.py | Tablas del manuscrito | processed/tables2.json |
| s13_descriptive_tests.py | Pruebas de Fisher (incidencia final y casos severos), Mann–Whitney del AUDPS por palma y tasas de recaída | tables/descriptive_tests.csv |
| fig01 … fig07 | Figuras 1–7 del manuscrito | results/figures/main |
| figS1 … figS6 | Figuras suplementarias S1–S6 | results/figures/supplementary |

Módulos de apoyo: `config.py` (rutas), `common.py` (lectura de datos y funciones comunes), `figstyle.py` (estilo, colores y revisión automática de traslapes en las figuras), `fig_temporal_base.py` (funciones compartidas por las Figuras 1 y 2).

## Reproducibilidad

Las semillas aleatorias están fijas. Se ejecutó todo el flujo desde cero en una copia limpia, y los datos depurados y todas las tablas de resultados (modelos temporales, análisis espacial, geoestadística, Knox, modelos bayesianos y simulación) coincidieron exactamente con los del manuscrito.

Para revisar los traslapes de texto al generar una figura:

```bash
FIGCHECK=1 python fig04_spatial_incidence.py
```
