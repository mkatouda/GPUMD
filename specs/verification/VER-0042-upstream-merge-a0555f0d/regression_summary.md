run_regression.py --suite full, baseline=develop 0f211a1d, candidate=merge (staged), both -arch=sm_86 -DDEBUG
Summary: 256 passed, 1 failed; relations 25/25 passed
Only failure: replicate_after_run (stdout text): upstream corrected message "in xy and yz by strain 0." -> "in xy and yx by strain 0." (typo fix, not numeric).
No known-nondeterministic case failed in this run.
