import argparse
from commands import clean_data,impute_data,znorm,train_lstm,predict

def build_parser():
    parser = argparse.ArgumentParser(
        description="Project command-line interface"
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # python main.py clean_data 
    clean_parser = subparsers.add_parser("clean_data")
    clean_parser.add_argument("--input", default= r'data\raw')
    clean_parser.add_argument("--output", default= r'data')
    clean_parser.add_argument("--t",default = 12)
    clean_parser.set_defaults(func=clean_data.run)

    # python main.py impute_data
    impute_parser = subparsers.add_parser("impute_data")
    impute_parser.add_argument("--input", default= r'data')
    impute_parser.add_argument("--output", default= r'data\processed')
    impute_parser.add_argument("--split", default='split_12hr.csv')
    impute_parser.add_argument("--t", default= 12)
    impute_parser.set_defaults(func=impute_data.run)

    # python main.py znorm
    znorm_parser = subparsers.add_parser("znorm")
    znorm_parser.add_argument("--input", default= r'data/processed')
    znorm_parser.add_argument("--output", default= r'data/processed')
    znorm_parser.add_argument("--split", default='split_12hr.csv')
    znorm_parser.add_argument("--t", default= 12)
    znorm_parser.set_defaults(func=znorm.run)

    # python main.py train_lstm 
    train_parser = subparsers.add_parser("train_lstm")
    train_parser.add_argument("--data_dir", type=str,default= r'data/processed')
    train_parser.add_argument("--output_dir", type=str,default= r'data/models')
    train_parser.add_argument("--split",default="split_12hr.csv")    
    train_parser.add_argument("--t", type=int, default= 12)

    # Hyperparameters
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batchsize", type=int, default=32)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--hiddensize", type=int, default=32)
    train_parser.add_argument("--numlayer", type=int, default=1)

    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.set_defaults(func=train_lstm.run)

    # python main.py predict 
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--model_path",type=str,default=r'data\models\LSTM_12.pt')
    predict_parser.add_argument("--input", default= r'data/processed')
    predict_parser.add_argument("--output", default= r'data/models')   
    predict_parser.add_argument("--split", default='split_12hr.csv')
    predict_parser.add_argument("--t", type=int, default= 12)

    predict_parser.add_argument("--seed", type=int, default=42)
    predict_parser.set_defaults(func=predict.run)

    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()