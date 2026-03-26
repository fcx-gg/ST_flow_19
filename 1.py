import numpy as np

# data = np.load('Experiment/PEMS04_embed_size64_6to20/output_epoch_79_test.npz')
# print(data.files)
# print(data['input'])
# print(data['prediction'])
# print(data['data_target_tensor'])



# data = np.load('Experiment/PEMS04_embed_size64/output_epoch_79_test.npz')
# print(data.files)
# print(data['input'])
# print(data['prediction'])
# print(data['data_target_tensor'])

# data = np.load('PEMS04/PEMS04_weekday_6to20.npz')
# print(data.files)
# print(data['data'])

# data = np.load('PEMS04/pems04.npz')
# print(data.files)
# print(data['data'])

# data = np.load('PEMS04/pems04_r1_d0_w0_2loss_astcgn.npz')
# print(data.files)
# print(data['train_target'].shape)

# data = np.load('Experiment/PEMS04_embed_size64/output_epoch_79_test.npz')
# print(data.files)
# print(data['prediction'])
# print(data['data_target_tensor'])

# data = np.load('PEMS04/PEMS04_weekday_6to20_weekday_2loss_astcgn.npz')
# print(data.files)
# print(data['train_target'].shape)
# print(data['test_target'])

data = np.load('PEMS04/pems04_r1_d0_w0_2loss_astcgn.npz')
print(data.files)
print(data['train_target'].shape)
print(data['test_target'])


