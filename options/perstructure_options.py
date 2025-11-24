from .train_options import TrainOptions


class PerStructureOptions(TrainOptions):
    """
    Options for the per-structure multi-binary-head model.

    Inherits shared fields and training hyperparameters from TrainOptions:
      - dataroot, gpu_ids, train_ids, val_ids, test_ids
      - batch_size, lr, num_epochs, etc.

    Additional fields:
      - input_modalities: list of image modality folders
      - binary_heads: list of GT folders, one per binary head
                      e.g. ['GT_LargeVessel', 'GT_Capillary', 'GT_FAZ', 'GT_Artery', 'GT_Vein']
    """
    def initialize(self, parser):
        # inherit everything from TrainOptions (which already calls BaseOptions)
        parser = TrainOptions.initialize(self, parser)

        # INPUT MODALITIES (you can change default if you want a subset)
        parser.add_argument(
            '--input_modalities',
            type=list,
            default=['OCTA(OPL_BM)', 'OCTA(FULL)', 'OCTA(ILM_OPL)'],
            help='folder names of input image modalities, relative to dataroot'
        )

        # ONE BINARY HEAD PER STRUCTURE (each is a separate GT folder)
        parser.add_argument(
            '--binary_heads',
            type=list,
            default=[
                'GT_LargeVessel',
                'GT_Capillary',
                'GT_FAZ',
                'GT_Artery',
                'GT_Vein',
            ],
            help='each entry is a GT folder name used to build a binary mask for one head'
        )

        return parser
