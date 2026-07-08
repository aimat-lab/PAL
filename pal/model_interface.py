
import sys, gc
import numpy as np
from mpi4py import MPI

DINT = np.int64
DFLOAT = np.float64

RANK_EXCHANGE = 0                                  # rank of exchange process
RANK_MG = 1                                        # rank of manager process


class ModelInterface(object):
    """
    Interface connected to user defined model.
    """
    def __init__(self, comm_ml, comm_ml_pred, comm_pred_ex, comm_mg_ml, rank, rank_ml, result_dir, gpu_i, mode, model_module):
        self.comm_ml = comm_ml
        self.comm_ml_pred = comm_ml_pred
        self.comm_pred_ex = comm_pred_ex
        self.comm_mg_ml = comm_mg_ml
        self.rank = rank
        self.rank_ml = rank_ml
        self.mode = mode
        self.worker = model_module.UserModel(rank, result_dir, gpu_i, mode)

    def run_prediction_kernel(self, fixed_size_data, n_gene):
        stop_run = False                           # stop signal from generators to shutdown entire active learning workflow
        stop_run_2 = False                         # stop signal from training kernel to shutdown entire active learning workflow
        comm_data_size = True
        req_weight = None                          # MPI request object to check the communication status
        while not stop_run:
            if req_weight is None:
                # start the communication process with ML to receive new model weights
                weight_collect = None
                weight_size = self.worker.get_weight_size()
                assert type(weight_size) is int, "Error at Prediction: the weight_size returned by UserModel.get_weight_size() should be an integer."
                weight_array = np.empty((weight_size+1,), dtype=DFLOAT)
                req_weight = self.comm_ml_pred.Iscatter([weight_collect, MPI.DOUBLE], [weight_array, MPI.DOUBLE], root=0)
            elif req_weight.Test():
                # new weights received
                # update the prediction model weights
                print(f"Rank {self.rank}: Weight receive.")
                req_weight = None
                stop_run_2 = (weight_array[0] == 1)
                self.worker.update(weight_array[1:])
                del weight_array
                gc.collect()

            #######################################################
            #    receive new inputs from Gene through EXCHANGE    #
            #######################################################
            if comm_data_size:
                data_size_recv = np.empty((n_gene+1,), dtype=DINT)

                # data size info scattered by the controller
                self.comm_pred_ex.Bcast([data_size_recv, MPI.LONG], root=0)
                #data_size_total = np.sum(data_size_recv) + 1
                data_section = [sum(data_size_recv[:i]) for i in range(1, data_size_recv.shape[0])]

            # receive data from EXCHANGE controller kernel
            recvbuf = np.empty((np.sum(data_size_recv),), dtype=DFLOAT)
            self.comm_pred_ex.Bcast([recvbuf, MPI.DOUBLE], root=0)
            # organize received data
            stop_run = True if recvbuf[0] == 1 else False
            data_to_pred = np.split(recvbuf, data_section, axis=0)[1:]
            ################# Done ##################

            if stop_run:
                # active learning stoped by generators
                break
            # stop signal from the training kernel
            stop_run = stop_run_2

            # make prediction
            data_to_gene = self.predict(data_to_pred)

            ######################################################
            #    send prediction back to Gene through EXCHANGE   #
            ######################################################
            # organize the data_to_gene to be collected by Exchange
            data_size_send = np.empty((len(data_to_gene),), dtype=DINT)
            data_send = []
            for i in range(0, len(data_to_gene)):
                data_size_send[i] = len(data_to_gene[i])
                data_send = np.append(data_send, data_to_gene[i], axis=0)
            # communicate the data size info
            if comm_data_size:
                data_size_gather = None

                if fixed_size_data:
                    # communicate data size info only once if sizes are fixed
                    comm_data_size = False
                    data_size_send_record = data_size_send.copy()

                # data size info gathered by the controller
                self.comm_pred_ex.Gather([data_size_send, MPI.LONG], [data_size_gather, MPI.LONG], root=0)
            else:
                assert data_size_send.shape == data_size_send_record.shape, "Error at Prediction: size is not fixed for data_to_gene returned by UserModel.predict(). Check your implementation or set fixed_size_data to False in al_setting."
                assert (data_size_send == data_size_send_record).all(), "Error at Prediction: size is not fixed for data_to_gene returned by UserModel.predict(). Check your implementation or set fixed_size_data to False in al_setting."

            # send data to EXCHANGE controller kernel
            stop_signal = 1.0 if stop_run else 0.0
            data_send = np.append([stop_signal,], data_send, axis=0)
            data_received = None
            self.comm_pred_ex.Gather([data_send, MPI.DOUBLE], [data_received, MPI.DOUBLE], root=0)
            ################# Done ##################

        # call stop run before terminating
        self.worker.stop_run()

        print(f"Rank {self.rank}: Prediction process terminated.")

    def run_training_kernel(self, retrain_size, adjust_orcale, n_ml):
        req_weight = None
        stop_run = False
        stop_retrain = False
        #############################################################
        # wait for the new training data before starting retraining #
        #############################################################
        # receive data size info
        data_size_recv = np.empty((retrain_size*2+1,), dtype=DINT)
        new_data_req = self.comm_mg_ml.Ibcast([data_size_recv, MPI.LONG], root=0)
        new_data_req.wait()
        # receive new data points
        recv_data = np.empty((np.sum(data_size_recv),), dtype=DFLOAT)
        self.comm_mg_ml.Bcast([recv_data, MPI.DOUBLE], root=0)
        # organize received data
        stop_run = True if recv_data[0] == 1 else False
        oracl_data_arrive = int(recv_data[1])    # indicate the number of data in the oracle buffer of MG
        data_section = [sum(data_size_recv[:i]) for i in range(1, data_size_recv.shape[0])]
        new_data = np.split(recv_data, data_section, axis=0)[1:]
        assert len(new_data) == retrain_size*2, f"Error at ML: number of elements received at ML is {len(new_data)} and not match the retrain_size {retrain_size}."
        # split the input and target of the new training data
        dataset_new = []
        for i in range(0, len(new_data), 2):
            dataset_new.append([new_data[i], new_data[i+1]])
        ########################## END ##############################

        if not stop_run:
            self.worker.add_trainingset(dataset_new)
            if adjust_orcale and oracl_data_arrive != -1: # and stop_retrain
                # TODO check stop_retrain condition.
                # receive data size info
                data_size_recv = np.empty((oracl_data_arrive,), dtype=DINT)
                self.comm_mg_ml.Bcast([data_size_recv, MPI.LONG], root=0)
                # receive oracle data
                to_orcl_buffer = np.empty((np.sum(data_size_recv),), dtype=DFLOAT)
                self.comm_mg_ml.Bcast([to_orcl_buffer, MPI.DOUBLE], root=0)
                data_section = [sum(data_size_recv[:i]) for i in range(1, data_size_recv.shape[0])]
                to_orcl_buffer = np.split(to_orcl_buffer, data_section, axis=0)
                # make prediction with up-to-date models
                pred_res = self.predict(to_orcl_buffer)
                # send prediction back to MG
                data_size_send = np.empty((len(pred_res),), dtype=DINT)
                data_send = []
                for i in range(0, len(pred_res)):
                    data_size_send[i] = len(pred_res[i])
                    data_send = np.append(data_send, pred_res[i], axis=0)
                self.comm_mg_ml.Gather([data_size_send, MPI.LONG], [None, MPI.LONG], root=0)
                self.comm_mg_ml.Gather([data_send, MPI.DOUBLE], [None, MPI.DOUBLE], root=0)
                # free memory
                del pred_res, data_send
                gc.collect()
        while not stop_run:
            # start non-blocking MPI receive process for new training data
            data_size_recv = np.empty((retrain_size*2+1,), dtype=DINT)
            new_data_req = self.comm_mg_ml.Ibcast([data_size_recv, MPI.LONG], root=0)

            # start retraining while waiting for new training data
            if not stop_retrain:
                stop_run_1 = self.worker.retrain(new_data_req)

            # wait for receiving new data points
            # retrainig should stop before or when receiving new data points
            new_data_req.wait()
            recv_data = np.empty((np.sum(data_size_recv),), dtype=DFLOAT)
            self.comm_mg_ml.Bcast([recv_data, MPI.DOUBLE], root=0)

            # organize received data
            stop_run_2 = True if recv_data[0] == 1 else False

            if stop_run_2:
                break

            oracl_data_arrive = int(recv_data[1])    # indicate the number of data in the oracle buffer of MG
            data_section = [sum(data_size_recv[:i]) for i in range(1, data_size_recv.shape[0])]
            new_data = np.split(recv_data, data_section, axis=0)[1:]
            assert len(new_data) == retrain_size*2, f"Error at ML: number of elements received at ML is {len(new_data)} and not match the retrain_size {retrain_size}."
            # split the input and target of the new training data
            dataset_new = []
            for i in range(0, len(new_data), 2):
                dataset_new.append([new_data[i], new_data[i+1]])

            # TODO check sto_retrain, stop_run conditions.
            # TODO Why is the training kernel responsible for predictions?
            if adjust_orcale and oracl_data_arrive != -1:
                # receive data size info
                data_size_recv = np.empty((oracl_data_arrive,), dtype=DINT)
                self.comm_mg_ml.Bcast([data_size_recv, MPI.LONG], root=0)
                # receive oracle data
                to_orcl_buffer = np.empty((np.sum(data_size_recv),), dtype=DFLOAT)
                self.comm_mg_ml.Bcast([to_orcl_buffer, MPI.DOUBLE], root=0)
                data_section = [sum(data_size_recv[:i]) for i in range(1, data_size_recv.shape[0])]
                to_orcl_buffer = np.split(to_orcl_buffer, data_section, axis=0)
                # make prediction with up-to-date models
                pred_res = self.predict(to_orcl_buffer)
                # send prediction back to MG
                data_size_send = np.empty((len(pred_res),), dtype=DINT)
                data_send = []
                for i in range(0, len(pred_res)):
                    data_size_send[i] = len(pred_res[i])
                    data_send = np.append(data_send, pred_res[i], axis=0)
                self.comm_mg_ml.Gather([data_size_send, MPI.LONG], [None, MPI.LONG], root=0)
                self.comm_mg_ml.Gather([data_send, MPI.DOUBLE], [None, MPI.DOUBLE], root=0)
                # free memory
                del pred_res, data_send
                gc.collect()

            # add new data points to the training set
            self.worker.add_trainingset(dataset_new)

            # save the current progress/data/state of machine learning progress
            self.worker.save_progress(stop_run=False)

            if stop_retrain: continue

            # get model weights
            weight_array = self.worker.get_weight()
            assert len(weight_array.shape) == 1, "Error at Prediction: the weight_array returned by UserModel.get_weight() should be an 1-D numpy array."

            # collect weight array at the first ML process
            if self.rank == self.rank_ml[0]:
                weight_array_collect = np.empty((n_ml*(weight_array.shape[0]+1)), dtype=DFLOAT)
            else:
                weight_array_collect = None
            self.comm_ml.Gather([np.append(np.array([stop_run_1,]).astype(DFLOAT),weight_array,axis=0), MPI.DOUBLE], [weight_array_collect, MPI.DOUBLE], root=0)

            # distribute the weight array to each PL process
            if self.rank == self.rank_ml[0]:
                #stop_run_array = np.zeros(n_ml,)
                if req_weight != None:
                    req_weight.Wait()
                stop_run_array = weight_array_collect.reshape(n_ml, weight_array.shape[0]+1)[:,0]
                stop_run_1 = (stop_run_array != 0).any()
                weight_array_collect.reshape(n_ml, weight_array.shape[0]+1)[:,0] = np.array([stop_run_1,]).astype(DFLOAT)
                weight_array_collect = np.concatenate((np.append(np.array([stop_run_1,]).astype(DFLOAT), weight_array, axis=0), weight_array_collect), axis=0)
                weight_array = np.empty((weight_array.shape[0]+1), dtype=DFLOAT)
                req_weight = self.comm_ml_pred.Iscatter([weight_array_collect, MPI.DOUBLE], [weight_array, MPI.DOUBLE], root=0)

            # broadcast the stop run signal to all training processes
            stop_retrain = self.comm_ml.bcast(stop_run_1, root=0)

            # free memory
            del weight_array, weight_array_collect
            gc.collect()

        # call stop run before terminating
        self.worker.stop_run()

        print(f"Rank {self.rank}: Training process terminated.")

    def predict(self, input_list):
        """
        Interface to user defined predict method.

        Args:
            input_list (list): list of user defined model inputs. [1-D numpy.ndarray, 1-D numpy.ndarray, ...]
                               size is equal to number of generator processes
                               Source: list of data_to_pred from GeneInterface.generate_new_data().

        Returns:
            data_to_gene_list (list): predictions returned to Generator. [1-D numpy.ndarray, 1-D numpy.ndarray, ...]
                                      size should be equal to number of generator processes
                                      Destination: list of data_to_gene at GeneInterface.generate_new_data().
        """
        data_to_gene_list = self.worker.predict(input_list)
        assert len(data_to_gene_list) == len(input_list), f"Error at Prediction: the data_to_gene_list returned by UserModel.predict() should have the same number of elements as input_list (size {len(input_list)}). Now {len(data_to_gene_list)}."
        for d in data_to_gene_list:
            assert len(d.shape) == 1, "Error at Prediction: every element in data_to_gene_list returned by UserModel.predict() should be an 1-D numpy array."
        return data_to_gene_list
