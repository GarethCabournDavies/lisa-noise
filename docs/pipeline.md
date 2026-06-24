# Running the pipeline

## Submit to HTCondor

```bash
lisa-noise-pipe submit --config conf.yaml --scheduler condor
```

then submit with

```bash
condor_submit_dag pipeline.submit
```

## Run a single segment directly

```bash
lisa-noise-pipe run --config conf.yaml --segment 0
```
