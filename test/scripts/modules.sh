set -e

RUN_MODULE=${RUN_MODULE:-"p2p"}
RUN_MODULE=$(echo ${RUN_MODULE} | tr '[:upper:]' '[:lower:]')

if [ ${RUN_MODULE} == "rs" ] || [ ${RUN_MODULE} == "reduce_scatter" ]; then
    RUN_MODULE="reducescatter"
elif [ ${RUN_MODULE} == "ar" ] || [ ${RUN_MODULE} == "all_reduce" ]; then
    RUN_MODULE="allreduce"
elif [ ${RUN_MODULE} == "ag" ] || [ ${RUN_MODULE} == "all_gather" ]; then
    RUN_MODULE="allgather"
elif [ ${RUN_MODULE} == "a2a" ] || [ ${RUN_MODULE} == "all2all" ] || [ ${RUN_MODULE} == "all_to_all" ]; then
    RUN_MODULE="alltoall"
elif [ ${RUN_MODULE} == "bc" ] || [ ${RUN_MODULE} == "broadcast" ]; then
    RUN_MODULE="brocast"
fi
