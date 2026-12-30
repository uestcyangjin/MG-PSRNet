import argparse


def get_args():
    parser = argparse.ArgumentParser(description='MGPSRNET')

    parser.add_argument('--model', '-mo', type=str, default='resnet26_progressive_fourier_global')    #model_name
    parser.add_argument('--dataset', '-data', type=str, default="covid")
    parser.add_argument('--num_classes', '-c', type=int, default=2)
    parser.add_argument('--train_batch_size', '-trb', type=int, default=64)
    parser.add_argument('--test_batch_size', '-tsb', type=int, default=64)
    parser.add_argument('--val_batch_size', '-valb', type=int, default=64)
    parser.add_argument('--lr', '-l', type=float, default=1e-3, help='Learning Rate')
    parser.add_argument('--pretrained', '-ptr', type=bool, default=False, help='pretrained on ImageNET?')
    parser.add_argument('--loss_gac','-loss',type=bool,default=False,help='Using Loss_GAC during training or not')
    parser.add_argument('--lambda_cons','-lambda',type=float,default=0.1,help='the weight of Loss_GAC if use it')
    parser.add_argument('--gtrans_for_train',type = bool, default= False, help='Using Group Transforms on Training Data?')   #False
    parser.add_argument('--gtrans_for_test',type = bool, default= True, help='Using Group Transforms on Test Data?')
    parser.add_argument('--gtrans_for_val',type = bool, default= True, help='Using Group Transforms on Validation Data?')

    parser.add_argument('--num_epochs', '-e', type=int, default= 100)
    parser.add_argument('--maxiter', '-m', type=int, default=60000)
    parser.add_argument('--alpha', '-a', type=int, default=32)
    parser.add_argument('--momentum', type=float, default=0.9, help='Optimizer Momentum')
    parser.add_argument('--decay', '-d', type=float, default=5e-4, help='L2 norm')
    parser.add_argument('--out', '-o', type=str, default='result', help='Output folder path')
    parser.add_argument('--gpu', '-g', type=str, default=0)
    parser.add_argument('--seed', '-s', type=int, default=42)
    parser.add_argument("--num_workers", default=16, type=int, help="Number of workers")

    args = parser.parse_args()
    return args

def save_args(args, filepath):
    with open(filepath, "w") as f:
        for k, v in vars(args).items():
            f.write(f"{k}: {v}\n")

if __name__ == "__main__":
    args = get_args()
    print(args)

