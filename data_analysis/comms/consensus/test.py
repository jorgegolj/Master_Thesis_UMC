import h5py
with h5py.File("/scratch/users/P103630/data/pp/HC/comms/windows/HC_log_e_data_summary.h5", "r") as f:
    print(list(f.keys()))
    dataset = f["sub_002"]["run_log_e"]["015"]["data"]
    data_array = dataset[:]
    print(data_array.shape)
