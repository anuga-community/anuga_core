This directory contains a demo of using checkpointing which 
allows for a restart after an unusual interuption of a long run.

runCheckpoint.py  pickles the whole domain (set_checkpointing). Also in parallel.
runRestart.py     saves the state in a small file without pickle (save_restart).
