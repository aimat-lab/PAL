
import sys
import numpy as np
from mpi4py import MPI

DINT = np.int64
DFLOAT = np.float64

RANK_EXCHANGE = 0                                  # rank of exchange process
RANK_MG = 1                                        # rank of manager process


class OrclInterface(object):
    """
    Interface connected to user defined Oracle.
    """
    def __init__(self, comm_world, rank, tag, result_dir, oracle_module):
        self.comm_world = comm_world
        self.rank = rank
        self.tag = tag
        self.worker = oracle_module.UserOracle(rank, result_dir)

    def run_kernel(self):
        while True:
            # receive data size from MG
            data_size_recv = np.empty((1,), dtype=DINT)
            self.comm_world.Recv([data_size_recv, MPI.LONG], source=RANK_MG, tag=self.tag)

            # receive input from MG
            data_recv = np.empty((int(data_size_recv[0]),), dtype=DFLOAT)
            self.comm_world.Recv([data_recv, MPI.DOUBLE], source=RANK_MG, tag=self.tag)
            stop_run = True if data_recv[0] == 1 else False
            input_for_orcl = data_recv[1:]

            # check if MG has sent out stop signal
            if stop_run:
                break

            # run orcale calculation for ground truth and stored in orcl_calc_res
            orcl_calc_res = self.worker.run_calc(input_for_orcl)
            assert len(orcl_calc_res.shape) == 1, "Error at Oracle: orcl_calc_res returned by UserOracle.run_calc() should be an 1-D numpy array."

            ############################################
            # send results of orcale calculation to MG #
            ############################################
            # orcl_calc_res is stored in the list (to_ml_buffer) at MG and is sent to ML for retraining
            # send data size info to MG
            self.comm_world.Send([np.array([input_for_orcl.shape[0], orcl_calc_res.shape[0],], dtype=DINT), MPI.LONG], dest=RANK_MG, tag=self.tag)
            # send data to MG
            self.comm_world.Send([np.append(input_for_orcl, orcl_calc_res, axis=0), MPI.DOUBLE], dest=RANK_MG, tag=self.tag)
            ####################END####################

        # call stop run before terminating
        self.worker.stop_run()
        print(f"Rank {self.rank}: Oracle process terminated.")
