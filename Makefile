# make figures   redraw every figure and Table 1 from the saved fits, then check the numbers in the text (minutes)
# make all       recompute everything from the image cut-outs first (about an hour on 10 cores)
# make fits, make inject, ... run single steps. JOBS=4 limits the number of processes.
PY ?= python3
export JOBS

.PHONY: figures all slopes shadows stereo fits inject summary plots check test
figures: summary plots check

all:
	$(MAKE) slopes
	$(MAKE) shadows stereo
	$(MAKE) fits
	$(MAKE) inject
	$(MAKE) figures

slopes:   ; cd code && $(PY) slopes.py
shadows:  ; cd code && $(PY) shadows.py
stereo:   ; cd code && $(PY) stereo_066.py
fits:     ; cd code && $(PY) run_fits.py
inject:   ; cd code && $(PY) inject.py
summary:  ; cd code && $(PY) summarise.py
plots: summary ; cd code && $(PY) figures.py && $(PY) residuals.py
check: summary ; cd code && $(PY) check_numbers.py
test:     ; cd code && $(PY) fastrender.py
