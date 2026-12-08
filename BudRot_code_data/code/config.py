"""Project paths. All scripts import these constants, so the project can be moved anywhere.
Set the environment variable BUDROT_BASE to override the project root."""
import os
from pathlib import Path
BASE = Path(os.environ.get('BUDROT_BASE', Path(__file__).resolve().parents[1]))
RAW  = str(BASE / 'data' / 'raw')          # original Excel files supplied by the authors
PROC = str(BASE / 'data' / 'processed')    # curated data and intermediate results (csv, npy, pkl)
TAB  = str(BASE / 'results' / 'tables')    # result tables (csv)
FIG_MAIN = str(BASE / 'results' / 'figures' / 'main')
FIG_SUPP = str(BASE / 'results' / 'figures' / 'supplementary')
RAW_MAIN   = RAW + '/basedatostesis_acumulados_final.xlsx'   # 36-month database (sheet 'basedatostesis')
RAW_COORDS = RAW + '/base_corregida_coordenadas.xlsx'        # older copy with intact GPS strings
RAW_PC     = RAW + '/base_PC_18meses.xlsx'                    # 18-month P.C. file (GPS strings)
for _d in (PROC, TAB, FIG_MAIN, FIG_SUPP): os.makedirs(_d, exist_ok=True)
