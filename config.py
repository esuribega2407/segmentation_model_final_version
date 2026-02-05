import ml_collections
def get_config_efftrans():
    config = ml_collections.ConfigDict()
    config.config_name = "efftrans_model"
    config.dataset_path = 'data/data_ADS_All_P96_O64/'
    config.unbatch = True
    config.learning_rate = 0.001#0.001
    config.optimizer = 'SGD'
    config.weight_decay = 1e-4
    config.momentum = 0.9
    config.dropout = 0.2
    config.batch_size = 8  # Reducido para manejar limitaciones de memoria
    config.num_epochs = 30
    config.image_height = 96
    config.image_width = 96
    config.image_depth = 96
    config.image_channels = 1
    config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
    config.skip_connections = True
    config.data_augmentation = False
    config.loss_fnc = 'crossentropy'
    config.decoder_conv_localpath = False
    config.decoder_conv_globalpath = False
    config.act_func = 'leaky_relu'

    config.transformer = ml_collections.ConfigDict()
    config.transformer.patch_size = 8
    config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
    config.conv_projection = 1728 #512
    
    config.transformer.projection_dim = 96  # Debe coincidir con el último filtro del encoder (enc_filters[-1])
    config.transformer.units = [
        config.transformer.projection_dim * 3,  # (3) 288 --  (4) 384
        config.transformer.projection_dim,  # 96
    ]
    config.transformer.layers = 4  # 4
    config.transformer.num_heads = 4  # 8
    config.transformer.max_seq_len = 4096  # Longitud máxima de secuencia
    config.transformer.num_heads_per_stage = [4, 8, 8]
    config.transformer.dropout_rate = 0.1
    config.transformer.normalization_rate = 1e-4

    config.enc_filters = [32, 64, 96]
    config.dec_filters = [96, 64, 32]

    config.n_classes = 10 #10
    config.activation = 'softmax'

    config.dropout_rate = 0.2#0.2

    config.filter_data = True

    return config



def get_config_local_path_128():
    """
        Returns the transformer configuration for testing
    """

    config = ml_collections.ConfigDict()
    config.config_name = "testing"
    config.dataset_path = 'data/data_ADS_All_P128_O64/'
    config.unbatch = True
    config.learning_rate = 0.001#.001
    config.optimizer = 'SGD'  # SGD, adam
    config.weight_decay = 1e-4
    config.momentum = 0.9
    config.dropout = 0.2
    config.batch_size = 8
    config.num_epochs = 30
    config.image_height = 128
    config.image_width = 128
    config.image_depth = 128
    config.image_channels = 1
    config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
    config.skip_connections = True
    config.data_augmentation = False
    config.loss_fnc = 'dice_categorical'  # 'dice_focal_loss'#'dice_focal_loss'#'focal' #'dice_focal_loss'#'focal_tversky'#'weighted_crossentropy'#'dice_focal_loss'#'tversky' #crossentropy
    config.decoder_conv_localpath = False
    config.decoder_conv_globalpath = False
    config.act_func = 'leaky_relu'

    config.transformer = ml_collections.ConfigDict()
    config.transformer.patch_size = 8
    config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
    config.conv_projection = 4096 #512

    config.transformer.projection_dim = 128  # 64 #128
    config.transformer.units = [
        config.transformer.projection_dim * 3,  # (3) 1536 --  (4) 2048
        # config.transformer.projection_dim * 2,
        config.transformer.projection_dim,  # 512
        # config.transformer.projection_dim, # 64
    ]
    config.transformer.layers = 4  # 4
    config.transformer.num_heads = 4  # 8
    config.transformer.dropout_rate = 0.1
    config.transformer.normalization_rate = 1e-4

    config.enc_filters = [32, 64, 128]
    config.dec_filters = [128, 64, 32]

    config.n_classes = 10  # 27
    config.activation = 'softmax'

    config.dropout_rate = 0.2

    config.filter_data = True
    
    return config

def get_config_local_path_96_parallel():
    """
        Returns the transformer configuration for testing
    """

    config = ml_collections.ConfigDict()
    config.config_name = "testing"
    config.dataset_path = 'data/data_ADS_All_P96_O64/'
    config.unbatch = True
    config.learning_rate = 0.001#.001
    config.optimizer = 'SGD'  # SGD, adam
    config.weight_decay = 1e-4
    config.momentum = 0.9
    config.dropout = 0.2
    config.batch_size = 8
    config.num_epochs = 30
    config.image_height = 96
    config.image_width = 96
    config.image_depth = 96
    config.image_channels = 1
    config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
    config.skip_connections = True
    config.data_augmentation = False
    config.loss_fnc = 'crossentropy'  # 'dice_focal_loss'#'dice_focal_loss'#'focal' #'dice_focal_loss'#'focal_tversky'#'weighted_crossentropy'#'dice_focal_loss'#'tversky' #crossentropy
    config.decoder_conv_localpath = False
    config.decoder_conv_globalpath = False
    config.act_func = 'leaky_relu'

    config.transformer = ml_collections.ConfigDict()
    config.transformer.patch_size = 8
    config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
    config.conv_projection = 1728 #512

    # Eliminamos 'projection_dim' y ajustamos 'num_heads_per_stage' y 'layers_per_stage'
    config.transformer.num_heads_per_stage = [4, 8, 8]
    config.transformer.layers_per_stage = [1, 2, 3]
    config.transformer.dropout_rate = 0.1
    config.transformer.normalization_rate = 1e-4

    config.enc_filters = [32, 64, 96]
    config.dec_filters = [96, 64, 32]
    config.n_classes = 10
    config.activation = 'softmax'

    config.dropout_rate = 0.2

    config.filter_data = True
    
    return config


def get_config_local_path_96():
    """
        Returns the transformer configuration for testing
    """

    config = ml_collections.ConfigDict()
    config.config_name = "testing"
    config.dataset_path = 'data/data_ADS_All_P96_O64/'
    config.unbatch = True
    config.learning_rate = 0.001#.001
    config.optimizer = 'SGD'  # SGD, adam
    config.weight_decay = 1e-4
    config.momentum = 0.9
    config.dropout = 0.2
    config.batch_size = 8
    config.num_epochs = 30
    config.image_height = 96
    config.image_width = 96
    config.image_depth = 96
    config.image_channels = 1
    config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
    config.skip_connections = True
    config.data_augmentation = False
    config.loss_fnc = 'crossentropy'  # 'dice_focal_loss'#'dice_focal_loss'#'focal' #'dice_focal_loss'#'focal_tversky'#'weighted_crossentropy'#'dice_focal_loss'#'tversky' #crossentropy
    config.decoder_conv_localpath = False
    config.decoder_conv_globalpath = False
    config.act_func = 'leaky_relu'

    config.transformer = ml_collections.ConfigDict()
    config.transformer.patch_size = 8
    config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
    config.conv_projection = 1728 #512

    config.transformer.projection_dim = 96  # 64 #128
    config.transformer.units = [
        config.transformer.projection_dim * 3,  # (3) 1536 --  (4) 2048
        # config.transformer.projection_dim * 2,
        config.transformer.projection_dim,  # 512
        # config.transformer.projection_dim, # 64
    ]
    config.transformer.layers = 4  # 4
    config.transformer.num_heads = 4  # 8
    config.transformer.dropout_rate = 0.1
    config.transformer.normalization_rate = 1e-4

    config.enc_filters = [32, 64, 96]
    config.dec_filters = [96, 64, 32]

    config.n_classes = 18#10  # 27
    config.activation = 'softmax'

    config.dropout_rate = 0.2

    config.filter_data = True
    
    return config


def get_config_local_path_64():
    """
        Returns the transformer configuration for testing
    """

    config = ml_collections.ConfigDict()
    config.config_name = "testing"
    config.dataset_path = 'data/data_ADS_All_P64_O32/'
    config.unbatch = True
    config.learning_rate = 0.001#.001
    config.optimizer = 'SGD'  # SGD, adam
    config.weight_decay = 1e-4
    config.momentum = 0.9
    config.dropout = 0.2
    config.batch_size = 8
    config.num_epochs = 30
    config.image_height = 64
    config.image_width = 64
    config.image_depth = 64
    config.image_channels = 1
    config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
    config.skip_connections = True
    config.data_augmentation = False
    config.loss_fnc = 'crossentropy'  # 'dice_focal_loss'#'dice_focal_loss'#'focal' #'dice_focal_loss'#'focal_tversky'#'weighted_crossentropy'#'dice_focal_loss'#'tversky' #crossentropy
    config.decoder_conv_localpath = False
    config.decoder_conv_globalpath = False
    config.act_func = 'leaky_relu'

    config.transformer = ml_collections.ConfigDict()
    config.transformer.patch_size = 8
    config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
    config.conv_projection = 512 #512

    config.transformer.projection_dim = 64  # 64 #128
    config.transformer.units = [
        config.transformer.projection_dim * 3,  # (3) 1536 --  (4) 2048
        # config.transformer.projection_dim * 2,
        config.transformer.projection_dim,  # 512
        # config.transformer.projection_dim, # 64
    ]
    config.transformer.layers = 4  # 4
    config.transformer.num_heads = 4  # 8
    config.transformer.dropout_rate = 0.1
    config.transformer.normalization_rate = 1e-4

    config.enc_filters = [16, 32, 64]
    config.dec_filters = [64, 32, 16]

    config.n_classes = 10  # 27
    config.activation = 'softmax'

    config.dropout_rate = 0.2

    
    return config

# def get_config_local_path_32():
#     """
#         Returns the transformer configuration for testing
#     """

#     config = ml_collections.ConfigDict()
#     config.config_name = "testing"
#     config.dataset_path = 'data_64_32/'
#     config.unbatch = True
#     config.learning_rate = 0.0001#0.001
#     config.optimizer = 'adamax'  # SGD, adam
#     config.weight_decay = 1e-4
#     config.momentum = 0.9
#     config.dropout = 0.2
#     config.batch_size = 32
#     config.num_epochs = 10
#     config.image_height = 32
#     config.image_width = 32
#     config.image_depth = 32
#     config.image_channels = 1
#     config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
#     config.skip_connections = True
#     config.data_augmentation = False
#     config.loss_fnc = 'dice_focal_loss'  # 'dice_focal_loss'#'dice_focal_loss'#'focal' #'dice_focal_loss'#'focal_tversky'#'weighted_crossentropy'#'dice_focal_loss'#'tversky' #crossentropy
#     config.decoder_conv_localpath = False
#     config.decoder_conv_globalpath = False
#     config.act_func = 'leaky_relu'

#     config.transformer = ml_collections.ConfigDict()
#     config.transformer.patch_size = 8
#     config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
#     config.conv_projection = 256

#     config.transformer.projection_dim = 32  # 64 #128
#     config.transformer.units = [
#         config.transformer.projection_dim * 3,  # (3) 1536 --  (4) 2048
#         # config.transformer.projection_dim * 2,
#         config.transformer.projection_dim,  # 512
#         # config.transformer.projection_dim, # 64
#     ]
#     config.transformer.layers = 4  # 4
#     config.transformer.num_heads = 4  # 8
#     config.transformer.dropout_rate = 0.1
#     config.transformer.normalization_rate = 1e-4

#     config.enc_filters = [8, 16, 32]
#     config.dec_filters = [32, 16, 8]

#     config.n_classes = 38  # 27
#     config.activation = 'softmax'

#     return config

# def get_config_local_path_48():
#     """
#         Returns the transformer configuration for testing
#     """

#     config = ml_collections.ConfigDict()
#     config.config_name = "testing"
#     config.dataset_path = 'data_64_32/'
#     config.unbatch = True
#     config.learning_rate = 0.001
#     config.optimizer = 'adamax'  # SGD, adam
#     config.weight_decay = 1e-4
#     config.momentum = 0.9
#     config.dropout = 0.2
#     config.batch_size = 8
#     config.num_epochs = 10
#     config.image_height = 48
#     config.image_width = 48
#     config.image_depth = 48
#     config.image_channels = 1
#     config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
#     config.skip_connections = True
#     config.data_augmentation = False
#     config.loss_fnc = 'dice_focal_loss'  # 'dice_focal_loss'#'dice_focal_loss'#'focal' #'dice_focal_loss'#'focal_tversky'#'weighted_crossentropy'#'dice_focal_loss'#'tversky' #crossentropy
#     config.decoder_conv_localpath = False
#     config.decoder_conv_globalpath = False
#     config.act_func = 'leaky_relu'

#     config.transformer = ml_collections.ConfigDict()
#     config.transformer.patch_size = 16
#     config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
#     config.conv_projection = 196

#     config.transformer.projection_dim = 48  # 64 #128
#     config.transformer.units = [
#         config.transformer.projection_dim * 3,  # (3) 1536 --  (4) 2048
#         # config.transformer.projection_dim * 2,
#         config.transformer.projection_dim,  # 512
#         # config.transformer.projection_dim, # 64
#     ]
#     config.transformer.layers = 4  # 4
#     config.transformer.num_heads = 4  # 8
#     config.transformer.dropout_rate = 0.1
#     config.transformer.normalization_rate = 1e-4

#     config.enc_filters = [24, 32, 48]
#     config.dec_filters = [48, 32, 16]

#     config.n_classes = 28  # 27
#     config.activation = 'softmax'

#     return config

# def get_config_local_path_96():
#     """
#         Returns the transformer configuration for testing
#     """

#     config = ml_collections.ConfigDict()
#     config.config_name = "testing"
#     config.dataset_path = 'data_64_32/'
#     config.unbatch = True
#     config.learning_rate = 0.001
#     config.optimizer = 'adamax'  # SGD, adam
#     config.weight_decay = 1e-4
#     config.momentum = 0.9
#     config.dropout = 0.2
#     config.batch_size = 8
#     config.num_epochs = 10
#     config.image_height = 48
#     config.image_width = 48
#     config.image_depth = 48
#     config.image_channels = 1
#     config.image_size = (config.image_height, config.image_width, config.image_depth, config.image_channels)
#     config.skip_connections = True
#     config.data_augmentation = False
#     config.loss_fnc = 'dice_focal_loss'  # 'dice_focal_loss'#'dice_focal_loss'#'focal' #'dice_focal_loss'#'focal_tversky'#'weighted_crossentropy'#'dice_focal_loss'#'tversky' #crossentropy
#     config.decoder_conv_localpath = False
#     config.decoder_conv_globalpath = False
#     config.act_func = 'leaky_relu'

#     config.transformer = ml_collections.ConfigDict()
#     config.transformer.patch_size = 8
#     config.transformer.num_patches = (config.image_size[0] // config.transformer.patch_size) ** 3
#     config.conv_projection = 196

#     config.transformer.projection_dim = 48  # 64 #128
#     config.transformer.units = [
#         config.transformer.projection_dim * 3,  # (3) 1536 --  (4) 2048
#         # config.transformer.projection_dim * 2,
#         config.transformer.projection_dim,  # 512
#         # config.transformer.projection_dim, # 64
#     ]
#     config.transformer.layers = 4  # 4
#     config.transformer.num_heads = 4  # 8
#     config.transformer.dropout_rate = 0.1
#     config.transformer.normalization_rate = 1e-4

#     config.enc_filters = [24, 32, 48]
#     config.dec_filters = [48, 32, 16]

#     config.n_classes = 28  # 27
#     config.activation = 'softmax'

#     return config