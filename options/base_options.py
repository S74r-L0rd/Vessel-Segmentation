#a few codes come from https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix
import argparse

class BaseOptions():
    """This class defines options used during both training time.

    It also implements several helper functions such as parsing, printing.
    #It also gathers additional options defined in <modify_commandline_options> functions in both dataset class and model class.
    """

    def __init__(self):
        """Reset the class; indicates the class hasn't been initailized"""
        self.initialized = False

    """
    initializer for ROSE pretraining
    """
    """
    def initialize(self, parser):
        # POINT TO ROSE PRETRAIN FOLDER
        # parser.add_argument('--dataroot', default="C:/Users/aakas/OneDrive/Documents/UWA/Maters of IT/4. McCusker Internship/Models/Vincent's_model/TrainData/ROSE1_pretrain/OCTA_DATA", help='path to ROSE-1 fake OCTA_DATA')

        parser.add_argument('--dataroot', default="C:/Users/danuta.sampson.LEIDOMAIN/Documents/Segmentation/TrainData/ROSE1_pretrain/OCTA_DATA", help='path to ROSE-1 fake OCTA_DATA')
        
        parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids')

        # SPLIT THE ROSE SET – ADJUST IF YOU HAVE DIFFERENT COUNTS
        parser.add_argument('--train_ids', type=list, default=[0, 26],
                             help='train id number')
        parser.add_argument('--val_ids', type=list, default=[27, 30],
                             help='val id number')

        # ROSE has only one modality ('OCTA(OPL_BM)') and one label
        parser.add_argument('--modality_filename',
            type=list,
            default=['OCTA(OPL_BM)', 'GT_LargeVessel'],
            help='image modality + vessel label'
        )

        parser.add_argument('--data_size', type=list, default=[304,304])
        parser.add_argument('--in_channels', type=int, default=1)
        parser.add_argument('--channels', type=int, default=128)
        parser.add_argument('--saveroot', default='logs')
        parser.add_argument('--n_classes', type=int, default=2)

        self.initialized = True
        return parser

    """
    def initialize(self, parser):
        '''Define the common options that are used in both training and test.'''
        parser.add_argument('--dataroot', default='Vessel-Segmentation/testing_images', help='path to data')
        parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids')
        # number of training, testing, and validating images
        parser.add_argument('--train_ids',type=list,default=[0,35],help='train id number')
        parser.add_argument('--val_ids',type=list,default=[35,42],help='val id number')
        parser.add_argument('--test_ids',type=list,default=[42, 50],help='test id number')
        parser.add_argument(
            '--modality_filename', 
            type=list, 
            default=['OCTA(FULL)','Label/GT_Vein','Label/GT_Artery','Label/GT_Capillary','Label/GT_Vein','Label/GT_LargeVessel','Label/GT_FAZ'], 
            help='OCTA modalities and label folders; last ones are labels')
        parser.add_argument('--data_size', type=list, default=[304,304], help='input data size [H, W] separated with comma')
        parser.add_argument('--in_channels', type=int, default=3, help='input channels')
        parser.add_argument('--channels', type=int, default=128, help='channels')
        parser.add_argument('--saveroot', default='logs', help='path to save results')
        parser.add_argument('--n_classes', type=int, default=2, help='Artery, Vein, Capillary, Vessel, FAZ')
        self.initialized = True
        return parser

    def gather_options(self):
        """Initialize our parser with basic options(only once)."""
        if not self.initialized:  # check if it has been initialized
            parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)

        # get the basic options
        opt, _ = parser.parse_known_args()
        self.parser = parser

        return parser.parse_args()

    def print_options(self, opt):
        """Print and save options

        It will print both current options and default values(if different).
        """
        message = ''
        message += '----------------- Options ---------------\n'
        for k, v in sorted(vars(opt).items()):
            comment = ''
            default = self.parser.get_default(k)
            if v != default:
                comment = '\t[default: %s]' % str(default)
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '----------------- End -------------------'
        print(message)
        print('')

    def parse(self):
        """Parse our options"""
        opt = self.gather_options()
        self.print_options(opt)
        self.opt = opt
        return self.opt
