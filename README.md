# GPU keep-alive

`1.sh` starts a small GPU workload after the GPU has been idle for 20 minutes,
which keeps an idle-instance watchdog from shutting the machine down.

## Start the keep-alive monitor

```bash
cd /root/autodl-tmp/gpu-main
nohup ./1.sh >> monitor_stdout.log 2>&1 &
```

## Start an experiment (no manual stop required)

Put the experiment command after `run-with-gpu.sh`:

```bash
cd /root/autodl-tmp/gpu-main
./run-with-gpu.sh python /path/to/train.py --your-options
```

The wrapper creates an experiment marker, stops only this directory's `kk`
keep-alive process if it is running, and then starts the supplied command.
While the command runs, `1.sh` cannot start another `kk`.  On exit (success,
failure, or Ctrl-C), the marker is removed and normal 20-minute idle detection
resumes.  This keeps the original keep-alive behavior without a manual `kill`
before every experiment.

Run training in the foreground.  Commands that immediately detach their real
work into the background prevent the wrapper from knowing when to resume
keep-alive.
