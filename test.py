from args_utils import get_args
from utils.utils import *
from utils.net_factory import net_factory
from utils.data_factory import data_factory
from tqdm import tqdm
from datetime import datetime
from pathlib import Path


@torch.no_grad()
def validation(test_loader, model, test_num, error_dir=None):
    all_outputs, all_targets = [], []
    acc = 0.0

    with torch.no_grad():
        for batch in tqdm(test_loader, unit='batch'):
            inputs, targets = batch[:2]
            outputs = model(inputs.to(device))
            preds = torch.max(outputs, dim=1)[1]

            acc += torch.eq(preds, targets.to(device)).sum().item()
            all_outputs.append(outputs.cpu())  # 移到CPU节省显存
            all_targets.append(targets.cpu())

        all_outputs = torch.cat(all_outputs).numpy()
        all_targets = torch.cat(all_targets).numpy()
        auc, f1 = calculate_metrics_singlelabel(all_outputs, all_targets, args.num_classes)
        test_acc = acc / test_num

    return test_acc, auc, f1


def main(args):
    pre_weight_root = os.path.abspath(os.path.join(os.getcwd(), "result", "resume", "model_best_acc.pth"))
    data_test = data_factory(args.dataset, "test",args)
    test_num = data_test.__len__()

    model = net_factory(args.model, num_classes=args.num_classes,pretrained=False).to(device)

    model.load_state_dict(torch.load(pre_weight_root), strict=True)
    model.eval()
    error_root = (Path(args.error_dir) / args.dataset / args.model
                  / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                  if args.save_errors else None)
    for i in range(5):
        test_loader = torch.utils.data.DataLoader(data_test, batch_size=args.test_batch_size, shuffle=False,
                                                  num_workers=args.num_workers,drop_last=False,)
        error_dir = error_root / f"test_{i + 1:02d}" if error_root is not None else None
        test_acc, auc, f1 = validation(test_loader, model, test_num, error_dir=error_dir)
        print("The {}-th test".format(i+1))
        print("Using model: {}".format(args.model))
        print("Test accuracy: {}".format(test_acc))
        print("Test AUC: {}".format(auc))
        print("Test F1: {}".format(f1))


if __name__ == '__main__':
    args = get_args()
    device = torch.device("cuda:{}".format(args.gpu) if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))
    main(args)
