# Pion valence PDF, DY-only baseline (6 datasets, 333 points)

Datasets: E615, NA10_194, NA10_286, E537 (125 GeV), E326, E444.

## Files
Code (9): fk_valence_contract.py (data, t0 covariance, replicas, FK prediction), nn_valence_model.py (NN, preprocessing),
seagluon_priors.py (sea/gluon priors), train_replica.py (one replica fit), run_ensemble_full.py (ensemble driver),
plot_results.py (valence PDF), plot_seagluon.py (sea, gluon; needs hoppet+lhapdf),
momentum_fractions.py (momentum vs Q; needs hoppet+lhapdf), diognostic.py (the one diagnostic).
Data (3): Pion_FK_Table.h5, mc_replicas_500.npz, best_fit_params.json. Keep all in ONE folder, run from it.

## Run order
python3 run_ensemble_full.py --n-replicas 30 --tag dy      # 6000 epochs default
python3 diognostic.py --ensemble results/ensemble_dy.pkl
python3 plot_results.py --ensemble results/ensemble_dy.pkl
python3 plot_seagluon.py --ensemble results/ensemble_dy.pkl
python3 momentum_fractions.py --ensemble results/ensemble_dy.pkl

Smoke test (2 replicas, 150 epochs): chi2/N_central 1.37, mom_v 0.586, 333 points. Rebuilding the FK table
needs FKGRID.py / pion_fk_toolkit.py from your existing folder; not needed otherwise.
