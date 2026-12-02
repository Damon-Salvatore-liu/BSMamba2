# python imports
import argparse
import os
import glob
import time
from pprint import pprint
# torch imports
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.utils.data

# our code
from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import valid_one_epoch, ANETdetection, fix_random_seed



################################################################################
def main(args):
    """0. load config"""
    # sanity check
    if os.path.isfile(args.config):
        cfg = load_config(args.config)
    else:
        raise ValueError("Config file does not exist.")
    assert len(cfg['test_split']) > 0, "Test set must be specified!"
    if ".pth.tar" in args.ckpt:
        assert os.path.isfile(args.ckpt), "CKPT file does not exist!"
        ckpt_file = args.ckpt
    else:
        assert os.path.isdir(args.ckpt), "CKPT file folder does not exist!"
        if args.epoch > 0:
            ckpt_file = os.path.join(
                args.ckpt, 'epoch_{:03d}.pth.tar'.format(args.epoch)
            )
        else:
            ckpt_file_list = sorted(glob.glob(os.path.join(args.ckpt, '*.pth.tar')))
            ckpt_file = ckpt_file_list[-1]
        assert os.path.exists(ckpt_file)

    if args.topk > 0:
        cfg['model']['test_cfg']['max_seg_num'] = args.topk
    pprint(cfg)

    """1. fix all randomness"""
    # fix the random seeds (this will fix everything)
    _ = fix_random_seed(0, include_cuda=True)

    """2. create dataset / dataloader"""
    val_dataset = make_dataset(
        cfg['dataset_name'], False, cfg['test_split'], **cfg['dataset']
    )
    # set bs = 1, and disable shuffle
    val_loader = make_data_loader(
        val_dataset, False, None, 1, 4
    )

    """3. create model and evaluator"""
    # model
    model = make_meta_arch(cfg['model_name'], **cfg['model'])
    # 计算Flops
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # model_wrapper = ModelWrapperForFLOPs(model).to(device).eval()
    # batch_size = 1
    # input_channels= 6144
    # sequence_length = 768
    # dummy_inputs = torch.randn(batch_size, input_channels, sequence_length).to(device)
    # dummy_masks = torch.ones(batch_size, 1, sequence_length, dtype=torch.bool).to(device)
    # flops, params = profile(model_wrapper, inputs=(dummy_inputs, dummy_masks))
    # print("FLOPs=", str(flops/1e9) +'{}'.format("G"))
    # print("params=", str(params/1e6)+'{}'.format("M"))
    
    # not ideal for multi GPU training, ok for now
    model = nn.DataParallel(model, device_ids=cfg['devices'])
    
    # 计算模型参数
    # total_params = sum(p.numel() for p in model.parameters())
    # print(f"Total Parameters: {total_params}")


    """4. load ckpt"""
    print("=> loading checkpoint '{}'".format(ckpt_file))
    # load ckpt, reset epoch / best rmse
    checkpoint = torch.load(
        ckpt_file,
        map_location = lambda storage, loc: storage.cuda(cfg['devices'][0])
    )
    state_key = 'state_dict_ema' if args.weights == 'ema' else 'state_dict'
    print("Loading checkpoint weights: {}".format(state_key))
    model.load_state_dict(checkpoint[state_key])
    del checkpoint

    # set up evaluator
    det_eval, output_file = None, None
    output_dir = args.output_dir or os.path.dirname(ckpt_file) or '.'
    os.makedirs(output_dir, exist_ok=True)
    val_db_vars = val_dataset.get_attributes()
    if cfg['dataset_name'].lower() in ['lavdf','lavdfv2','tvil','psynd','tvilnotnone','psyndnotnone','avdeepfake1m']:
        output_file = os.path.join(output_dir, 'test_results.json')
    elif not args.saveonly:
        # val_db_vars = val_dataset.get_attributes()
        det_eval = ANETdetection(
            val_dataset.json_file,
            val_dataset.split[0],
            tiou_thresholds = val_db_vars['tiou_thresholds']
        )
    else:
        output_file = os.path.join(output_dir, 'test_results.pkl')

    if args.output_dir:
        with open(os.path.join(output_dir, 'eval_config.txt'), 'w') as fid:
            pprint({'config': cfg, 'checkpoint': os.path.abspath(ckpt_file),
                    'weights': state_key}, stream=fid)
    if output_file is not None:
        print("Evaluation results: {}".format(output_file))

    """5. Test the model"""
    print("\nStart testing model {:s} ...".format(cfg['model_name']))
    start = time.time()
    mAP = valid_one_epoch(
        val_loader,
        model,
        -1,
        evaluator=det_eval,
        output_file=output_file,
        ext_score_file=cfg['test_cfg']['ext_score_file'],
        # tb_writer=None,
        print_freq=args.print_freq,
        gt_file=val_dataset.json_file,
        subset=val_dataset.split[0],
        tiou_thre=val_db_vars['tiou_thresholds'],
        max_avg_nr_proposal=cfg['model']['test_cfg']['max_seg_num'],
        dataset_name=cfg['dataset_name']
    )
    end = time.time()
    print("All done! Total time: {:0.2f} sec".format(end - start))
    return

################################################################################
if __name__ == '__main__':
    """Entry Point"""
    # the arg parser
    parser = argparse.ArgumentParser(
      description='Evaluate BSMamba2 for temporal forgery localization')
    parser.add_argument('config', type=str, metavar='DIR',
                        help='path to a config file')
    parser.add_argument('ckpt', type=str, metavar='DIR',
                        help='path to a checkpoint')
    parser.add_argument('--weights', choices=['ema', 'model'], default='ema',
                        help='checkpoint weights to evaluate (default: ema)')
    parser.add_argument('--output-dir', default='', type=str,
                        help='result directory (default: checkpoint directory)')
    parser.add_argument('-epoch', type=int, default=-1,
                        help='checkpoint epoch')
    parser.add_argument('-t', '--topk', default=-1, type=int,
                        help='max number of output actions (default: -1)')
    parser.add_argument('--saveonly', action='store_true',
                        help='Only save the ouputs without evaluation (e.g., for test set)')
    parser.add_argument('-p', '--print-freq', default=10, type=int,
                        help='print frequency (default: 10 iterations)')
    args = parser.parse_args()
    main(args)
