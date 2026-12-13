#!/bin/bash
# usage: compare.sh RUN_DIR SEED
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=$1; S=$2; M="mpirun --allow-run-as-root -np 4"; W=/home/claude/wannier90/build/wannier90.x
cd $R
for v in orig tab; do
  $M /home/claude/pw2wan_$v.x < $S.pw2wan > pw2wan_$v.out 2>&1
  rm -rf cmp_$v; mkdir cmp_$v
  cp $S.amn $S.mmn $S.eig $S.nnkp cmp_$v/
  grep -v -i -E "wannier_plot|bands_plot|write_hr|write_xyz|restart" $S.win > cmp_$v/$S.win
  printf "\nwrite_hr = true\n" >> cmp_$v/$S.win
  (cd cmp_$v && $M $W $S > w90.log 2>&1)
  grep -E "compute_amn  " pw2wan_$v.out
done
