import time
from torch.profiler import  profile, ProfilerActivity

import torch.optim as optim

from tqdm import tqdm
from args_utils import get_args,save_args

from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from utils.utils import *
from utils.losses import classification_loss
from utils.net_factory import net_factory
from utils.data_factory import data_factory


def train_epoch(epoch, model, optimizer, iters, train_loader):
    torch.cuda.empty_cache()
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    running_loss = 0.0
    iters = iters
    train_steps = len(train_loader)
    with tqdm(total=train_steps,desc="Epoch{}/{}[Train]".format(epoch+1,args.num_epochs),unit='batch',
              colour='green',
              leave=True) as pbar:
        for batch_idx, (input, target) in enumerate(train_loader):
            input = input.cuda(device)
            label = target.cuda(device)
            optimizer.zero_grad()
            output = model(input)


            loss_cls = classification_loss(output, label)
            loss = loss_cls

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            iters += 1
            pbar.set_postfix({"loss": loss.item()})
            pbar.update(1)
            if iters == args.maxiter:
                break

    pbar.close()

    epoch_loss = running_loss / train_steps
    return epoch_loss


@torch.no_grad()
def validation(val_loader, model,val_num, epoch):
    all_outputs, all_targets = [], []
    acc=0.0

    val_loss_sum = 0.0
    val_sample_count = 0
    model.eval()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(tqdm(
                val_loader,
                desc=f"Epoch {epoch + 1}/{args.num_epochs}[Eval]",
                unit="batch"
        )):
            inputs = inputs.to(device)
            outputs = model(inputs)

            loss = classification_loss(outputs, targets.to(device))
            batch_size = targets.size(0)
            val_loss_sum += loss.item() * batch_size
            val_sample_count += batch_size
            preds = torch.max(outputs, dim=1)[1]
            acc+=preds.eq(targets.to(device)).sum().item()
            all_outputs.append(outputs.cpu())
            all_targets.append(targets.cpu())

        all_outputs = torch.cat(all_outputs).numpy()
        all_targets = torch.cat(all_targets).numpy()
        auc, f1 = calculate_metrics_singlelabel(all_outputs, all_targets, args.num_classes)
        val_acc = acc / val_num

        val_loss = val_loss_sum / val_sample_count
    return val_acc, auc, f1, val_loss


def train_loop(args):
    writer = SummaryWriter(log_dir=os.path.join(args.out, args.dataset, exp_name,'tensorboard_logs'))
    data_train = data_factory(args.dataset, "train",args)
    data_val = data_factory(args.dataset, "val",args)
    val_num = data_val.__len__()

    train_loader = torch.utils.data.DataLoader(data_train, batch_size=args.train_batch_size, shuffle=True,
                                               num_workers=args.num_workers,pin_memory=True, persistent_workers=True,prefetch_factor=4)
    val_loader = torch.utils.data.DataLoader(data_val, batch_size=args.val_batch_size, shuffle=False,
                                             num_workers=args.num_workers,pin_memory=True,persistent_workers=True,prefetch_factor=4)

    model = net_factory(args.model,num_classes=args.num_classes,pretrained=args.pretrained).to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    iters=0
    best_acc_tmp = 0.0

    for epoch in range(args.num_epochs):
        epoch_loss = train_epoch(epoch,model,optimizer,iters, train_loader)

        if device.type == "cuda":
            torch.cuda.synchronize(device)


        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        acc_epoch, auc_epoch, f1_epoch, val_loss_epoch =validation(val_loader, model, val_num, epoch)
        print('[epoch %d] train_loss: %.5f  val_accuracy: %.5f  val_auc: %.5f   val_f1:%.5f     val_loss:%.5f'%
              (epoch + 1, epoch_loss, acc_epoch, auc_epoch, f1_epoch, val_loss_epoch))

        writer.add_scalar("loss/epoch", epoch_loss, epoch + 1)
        with open(PATH_1, mode='a') as f:
            f.write("\t%d\t%f\t%f\n" % (epoch+1, epoch_loss,current_lr))
        with open(PATH_2, mode='a') as f:
            f.write("\t%d\t%f\n" % (epoch + 1, acc_epoch))
        with open(PATH_3, mode='a') as f:
            f.write("\t%d\t%f\n" % (epoch + 1, auc_epoch))
        with open(PATH_4, mode='a') as f:
            f.write("\t%d\t%f\n" % (epoch + 1, f1_epoch))
        with open(PATH_5, mode="a") as f:
            f.write("\t%d\t%f\n" % (epoch + 1, val_loss_epoch))


        if (epoch + 1) == args.num_epochs:
            os.makedirs(
                "{}/{}/{}/{}".format(args.out, args.dataset, exp_name, "training_state"),
                exist_ok=True)
            PATH_train = "{}/{}/{}/{}/{}.pth".format(args.out, args.dataset, exp_name, "training_state", "train_epoch_"+str(epoch + 1))
            torch.save(model.state_dict(), PATH_train)
        if acc_epoch >= best_acc_tmp:
            best_acc_tmp = acc_epoch
            if epoch > (args.num_epochs / 10):
                torch.save(model.state_dict(), PATH_acc)

    writer.close()


from datetime import datetime
if __name__ == '__main__':
    args=get_args()
    device = torch.device("cuda:{}".format(args.gpu) if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))
    time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = args.model + "_" + time_now
    #seed_dir = 'seed_'+str(args.seed)
    PATH_1 = "{}/{}/{}/trainloss_lr.txt".format(args.out, args.dataset, exp_name)
    PATH_2 = "{}/{}/{}/accuracy.txt".format(args.out, args.dataset, exp_name)
    PATH_3 = "{}/{}/{}/auc.txt".format(args.out, args.dataset, exp_name)
    PATH_4 = "{}/{}/{}/f1.txt".format(args.out, args.dataset, exp_name)
    PATH_5 = "{}/{}/{}/val_loss.txt".format(args.out, args.dataset, exp_name)
    PATH_acc = "{}/{}/{}/model_best_acc.pth".format(args.out, args.dataset, exp_name)
    PATH_auc = "{}/{}/{}/model_best_auc.pth".format(args.out, args.dataset, exp_name)
    PATH_f1 = "{}/{}/{}/model_best_f1.pth".format(args.out, args.dataset, exp_name)

    # random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    os.makedirs("{}".format(args.out), exist_ok=True)
    os.makedirs(os.path.join("{}".format(args.out), args.dataset), exist_ok=True)
    os.makedirs(os.path.join("{}".format(args.out), args.dataset, exp_name), exist_ok=True)

    save_args(args, os.path.join(args.out, args.dataset, exp_name, "args.txt"))
    train_loop(args)
