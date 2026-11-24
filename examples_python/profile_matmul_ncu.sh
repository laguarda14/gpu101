#!/bin/bash

METRICS="l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sector_hit_rate.pct,smsp__inst_executed_op_shared_ld.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sector_hit_rate.pct,dram__bytes_read.sum"

sudo $(which ncu) \
    --section-folder ~/ncu-sections \
    --target-processes all \
    --launch-skip 5 \
    --launch-count 1 \
    --metrics $METRICS \
    $(which python3) matmul_ncu.py bad 32 2>&1 \
  | grep -vE '==(WARNING|PROF)==|Set the HOME environment'
