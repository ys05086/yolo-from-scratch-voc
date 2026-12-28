import function as ftn
import numpy as np
import network as ntw
import torch
from tqdm import tqdm
# ----------- device config ----------- #
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using Device:', DEVICE)

# ----------- training settings ------- #
learning_rate = 0.00001
batch_size = 32
num_training = 50000

# ----------- user image settings ----- #
image_size = 448
grid_size = 7
bbox_count = 2
num_classes = 20
test_data_length = 1400

# ----------- saving settings --------- #
model_save_interval = 10000
pre_trained = False
# need overwrite?
overwrite = False
# if you want to overwrite: set number to overwrite
overwrite_num = 10

# ----------- labels and data path ---- #
annotation_path = ''
image_path = ''

load_data = ftn.LoadData(
    annotation_path,
    image_path,
    size = image_size,
    numbers = test_data_length, # test data length default= 1400
    seed = 42,
    set_test_data = True
)

# ------------ model config ---------- #
model = ntw.YOLO(
    bbox_count = bbox_count,
    num_classes = num_classes,
    grid_length = grid_size
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr = learning_rate,
    weight_decay = 1e-5
)

loss = ftn.LossFunction(
    lambda_coord = 5,
    lambda_noobj = 0.5,
    size = image_size,
    bbox_count = bbox_count,
    classes = num_classes
)

# ------------ training -------------- #
pbar = tqdm(
    range(0 ,num_training + 1),
    ncols = 150,
    desc = 'Training'
)

for it in pbar:
    batch_imgs, batch_gts = load_data.minibatch_training(
        batch_size = batch_size,
        grid_size = grid_size,
        size = image_size,
        bbox_count = bbox_count,
        classes = num_classes
    )

    model.train()
    optimizer.zero_grad()
    pred = model(torch.from_numpy(batch_imgs.astype(np.float32)).to(DEVICE))

    gt_tensor = torch.tensor(batch_gts, dtype = torch.float32).squeeze().to(DEVICE)

    # add loss
    train_loss, loss_1, loss_2, loss_3 = loss(pred, gt_tensor)


    pbar.set_postfix({
        'train_loss': train_loss.item(),
        'l1': loss_1.item(),
        'l2': loss_2.item(),
        'l3': loss_3.item(),
        'Lr': optimizer.param_groups[0]['lr']
    })

    train_loss.backward()
    optimizer.step()
    if it % 500 == 0:
        print_loss = (
                '\nTotal Loss:' + str(train_loss.item()) +
                '\nL1 Loss:' + str(loss_1.item()) +
                '\nL2 Loss:' + str(loss_2.item()) +
                '\nL3 Loss:' + str(loss_3.item())
        )
        tqdm.write(print_loss)

    if it % model_save_interval == 0 and it > 0:
        model.eval()

        for itest in range(test_data_length):
            test_img_i, test_gt_i = load_data.load_test_data(
                index = itest,
                grid_size = grid_size,
                size = image_size,
                bbox_count = bbox_count,
                classes = num_classes
            )

            with torch.no_grad():
                pred = model(torch.from_numpy(test_img_i.astype(np.float32)).to(DEVICE))
                gt_tensor = torch.tensor(test_gt_i, dtype = torch.float32).to(DEVICE)

    # learning rate decay
    if it == 25000:
        optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
    if it == 40000:
        optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
    if it == 100001:
        optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
