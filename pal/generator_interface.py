
import sys
import numpy as np
from mpi4py import MPI

DINT = np.int64
DFLOAT = np.float64

RANK_EXCHANGE = 0                                  # rank of exchange process
RANK_MG = 1                                        # rank of manager process


class GeneInterface(object):
    """
    Interface connected to user defined Generator.
    """
    def __init__(self, comm_gene_ex, rank, result_dir, gene_module):
        self.comm_gene_ex = comm_gene_ex
        self.rank = rank
        self.worker = gene_module.UserGene(rank, result_dir)

    def run_kernel(self, fixed_size_data):
        stop_run = False
        data_to_gene = None
        comm_data_size = True
        while not stop_run:
            # generate new data based on prediction from Pred
            # data_to_gene intilized to be None
            stop_run, data_to_pred = self.worker.generate_new_data(data_to_gene)
            assert len(data_to_pred.shape) == 1, "Error at Generator: the data_to_pred returned by UserGene.generate_new_data() should be an 1-D numpy array."
            assert type(stop_run) is bool, "Error at Generator: the stop_run returned by UserGene.generate_new_data() should be a bool variable."

            ##########################################
            #    send data to Pred through EXCHANGE    #
            ##########################################
            # communicate the data size info
            if comm_data_size:
                data_size_send = np.array([data_to_pred.shape[0] + 1,], dtype=DINT)
                data_size_gather = None
                # data size info gathered by the controller
                self.comm_gene_ex.Gather([data_size_send, MPI.LONG], [data_size_gather, MPI.LONG], root=0)
            else:
                # valid data size is fixed
                tmp = np.array([data_to_pred.shape[0] + 1,], dtype=DINT)
                assert tmp.shape == data_size_send.shape, "Error at Generator: size is not fixed for data_to_pred returned by UserGene.generate_new_data(). Check your implementation or set fixed_size_data to False in al_setting."
                assert (tmp == data_size_send).all(), "Error at Generator: size is not fixed for data_to_pred returned by UserGene.generate_new_data(). Check your implementation or set fixed_size_data to False in al_setting."

            # send data to EXCHANGE controller kernel
            stop_signal = 1.0 if stop_run else 0.0
            data_sent = np.append([stop_signal,], data_to_pred, axis=0).astype(DFLOAT, copy=False)
            data_received = None
            displs = None
            counts = None
            self.comm_gene_ex.Gatherv([data_sent, MPI.DOUBLE], [data_received, counts, displs, MPI.DOUBLE], root=0)
            ################# Done ##################

            #################################################
            #    receive data from Pred through EXCHANGE    #
            #################################################
            # communicate the data size info
            if comm_data_size:
                data_size_recv = np.empty((1,), dtype=DINT)
                data_size_gather = None

                if fixed_size_data:
                    # communicate data size info only once if sizes are fixed
                    comm_data_size = False

                # data size info scattered by the controller
                self.comm_gene_ex.Scatter([data_size_gather, MPI.LONG], [data_size_recv, MPI.LONG], root=0)
                data_size_recv = int(data_size_recv[0])

            # receive data from EXCHANGE controller kernel
            recvbuf = np.empty((data_size_recv,), dtype=DFLOAT)
            sendbuf = None
            counts = None
            displs = None
            self.comm_gene_ex.Scatterv([sendbuf, counts, displs, MPI.DOUBLE], [recvbuf, MPI.DOUBLE], root=0)
            # organize received data
            stop_run = True if recvbuf[0] == 1 else False
            save_progress = True if recvbuf[1] == 1 else False
            data_to_gene = recvbuf[2:]
            ################# Done ##################

            if save_progress:
                # save the current state and data of the generator
                self.worker.save_progress(stop_run)

        # call stop run before terminating
        self.worker.stop_run()

        print(f"Rank {self.rank}: Generator process terminated.")
