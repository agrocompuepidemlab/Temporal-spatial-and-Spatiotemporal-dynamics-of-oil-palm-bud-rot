"""Run the whole analysis in order. Usage:  python run_all.py            (everything)
                                       python run_all.py --figures  (only figures, from the saved results)"""
import subprocess, sys, time, os
HERE=os.path.dirname(os.path.abspath(__file__))
ANALYSIS=['s01_prepare_data','s02_repair_coordinates','s03_temporal_models','s00_build_organized_database','s04_planting_lattice',
          's05_spatial_incidence','s06_geostatistics_severity','s07_knox_test','s08_bayes_endemic_epidemic','s09_bayes_derived',
          's10_bayes_severity','s11_simulation','s12_tables','s13_descriptive_tests']
FIGURES=['fig01_temporal_dynamics','fig02_growth_models','fig03_kernel_density','fig04_spatial_incidence','fig05_severity_geostatistics',
         'fig06_bayesian','fig07_simulation','figS1_method_scheme','figS2_S5_spatial_supplement','figS6_kriging_nugget']
steps=FIGURES if '--figures' in sys.argv else ANALYSIS+FIGURES
for s in steps:
    t0=time.time(); print(f'> {s} ...',end=' ',flush=True)
    r=subprocess.run([sys.executable,os.path.join(HERE,s+'.py')],cwd=HERE,capture_output=True,text=True)
    if r.returncode: print('FAILED'); print(r.stdout[-2000:],r.stderr[-3000:]); sys.exit(1)
    print(f'ok ({time.time()-t0:.0f} s)')
print('Done. Results in ../results and ../data')
