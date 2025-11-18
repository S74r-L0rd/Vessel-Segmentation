from .train_options import TrainOptions


class MultiHeadOptions(TrainOptions):
    """
    Options for the multi head model.

    Inherits shared fields and training hyperparameters from TrainOptions:
      - dataroot, gpu_ids, train_ids, val_ids, test_ids
      - batch_size, lr, num_epochs, etc.
    And adds:
      - input_modalities: list of image modality folders
      - headA_modalities: label folders for head A
      - headB_modalities: label folders for head B
      - headC_modalities: optional label folders for head C
    """
    def initialize(self, parser):
        # This pulls in BaseOptions + training-specific options (batch_size, lr, num_epochs, ...)
        parser = TrainOptions.initialize(self, parser)

        # INPUT MODALITIES (3 OCTA PROJECTIONS)
        parser.add_argument(
            '--input_modalities',
            type=list,
            default=['OCTA(OPL_BM)', 'OCTA(FULL)', 'OCTA(ILM_OPL)'],
            help='folder names of input image modalities, relative to dataroot'
        )

        # HEAD A: Large vessel, capillary, FAZ
        parser.add_argument(
            '--headA_modalities',
            type=list,
            default=['GT_LargeVessel', 'GT_Capillary', 'GT_FAZ'],
            help='label folder names used to build a multi class map for head A'
        )

        # HEAD B: Artery vs vein
        parser.add_argument(
            '--headB_modalities',
            type=list,
            default=['GT_Artery', 'GT_Vein'],
            help='label folder names used to build a multi class map for head B'
        )

        # HEAD C: optional retinal layers or other structures (currently off)
        parser.add_argument(
            '--headC_modalities',
            type=list,
            default=[],
            help='optional label folder names for head C, for example retinal layers'
        )

        parser.add_argument(
            '--use_headC',
            action='store_true',
            help='enable the third head C during training and testing'
        )

        return parser

    """
    initializer for ROSE pretraining
    """
    """
    def initialize(self, parser):
        parser = TrainOptions.initialize(self, parser)

        # ROSE-1 has only one input modality
        parser.add_argument(
            '--input_modalities',
            type=list,
            default=['OCTA(OPL_BM)'],
            help='ROSE image folder'
        )

        # Only one label modality: vessels
        parser.add_argument(
            '--headA_modalities',
            type=list,
            default=['GT_LargeVessel'],
            help='ROSE vessel mask'
        )

        parser.add_argument('--headB_modalities', type=list, default=[])
        parser.add_argument('--headC_modalities', type=list, default=[])
        parser.add_argument('--use_headC', action='store_true')

        return parser
    """
