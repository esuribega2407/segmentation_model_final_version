import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.layers import Dropout
from model.blocks import *
from model import config

def model_local_path_96(config, inputs):
    conv_layers = inputs
    conv_blocks = []

    for filters in config.enc_filters:
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stride1_0"
        )(conv_layers)
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stride1_1"
        )(conv_layers)

        conv_blocks.append(conv_layers)
        print(f"Shape after conv_block_{filters}_stride1: {conv_layers.shape}")

        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=2,
            activation=config.act_func,
            name=f"down_conv_block_{filters}"
        )(conv_layers)
        print(f"Shape after down_conv_block_{filters}: {conv_layers.shape}")

    # Bottleneck projection
    conv_proj = ConvProjection(
        config.conv_projection,
        config.transformer.projection_dim,
        num_patches=config.transformer.num_patches,
        name='conv_projection'
    )(conv_layers)
    print(f"Shape after ConvProjection: {conv_proj.shape}")

    transformer_layers_path_1 = []
    for idx in range(config.transformer.layers):
        conv_proj = TransformerBlock(
            num_heads=config.transformer.num_heads,
            projection_dim=config.transformer.projection_dim, 
            dropout_rate=config.transformer.dropout_rate, 
            normalization_rate=config.transformer.normalization_rate, 
            transformer_units=config.transformer.units,
            activation='relu',
            name=f"transformer_block_{idx}"
        )(conv_proj)
        transformer_layers_path_1.append(conv_proj)
        print(f"Shape after transformer_block_{idx}: {conv_proj.shape}")

    dec = config.transformer.patch_size
    decoder_block_cup = DecoderBlockCup(
        target_shape=(
            config.image_height // dec, 
            config.image_width // dec, 
            config.image_depth // dec, 
            config.transformer.projection_dim
        ),
        filters=config.transformer.projection_dim,
        kernel_size=3,
        normalization_rate=config.transformer.normalization_rate,
        upsample=False,
        name=f'decoder_cup_{0}'
    )(conv_proj)
    print(f"Shape after DecoderBlockCup: {decoder_block_cup.shape}")
    deconv_layers = decoder_block_cup

    deconv_layers = ConvolutionalBlock(
        filters=config.dec_filters[0],
        kernel_size=3,
        strides=1,
        activation=config.act_func,
        name=f"deconv_block_{config.dec_filters[0]}_stride1_0"
    )(deconv_layers)
    print(f"Shape after deconv_block_{config.dec_filters[0]}_stride1_0: {deconv_layers.shape}")

    deconv_layers = ConvolutionalBlock(
        filters=config.dec_filters[0],
        kernel_size=3,
        strides=1,
        activation=config.act_func,
        name=f"deconv_block_{config.dec_filters[0]}_stride1_1"
    )(deconv_layers)
    print(f"Shape after deconv_block_{config.dec_filters[0]}_stride1_1: {deconv_layers.shape}")

    if config.decoder_conv_localpath:
        deconv_layers = DecoderTransposeBlock(
            filters=config.dec_filters[0],
            activation=config.act_func,
            name=f"transpose_{config.dec_filters[0]}"
        )(deconv_layers)
        print(f"Shape after transpose_{config.dec_filters[0]}: {deconv_layers.shape}")
    else:
        deconv_layers = DecoderUpsampleBlock(
            filters=config.dec_filters[0], 
            kernel_size=3,
            activation=config.act_func,
            name=f"upsample_{config.dec_filters[0]}"
        )(deconv_layers)
        print(f"Shape after upsample_{config.dec_filters[0]}: {deconv_layers.shape}")

    if config.skip_connections:
        skip_conn_1 = EncoderDecoderConnections(
            filters=config.dec_filters[0],
            kernel_size=3,
            upsample=False,
            activation=config.act_func,
            name=f"skip_connection_{config.dec_filters[0]}"
        )(conv_blocks[-1])

        deconv_layers = Concatenate()([skip_conn_1, deconv_layers])
        print(f"Shape after concatenating skip connection: {deconv_layers.shape}")

    i = 1
    for filters in config.dec_filters[1:]:
        shape = deconv_layers.shape[-1]

        deconv_layers = ConvolutionalBlock(
            filters=shape // 2,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_0"
        )(deconv_layers)
        print(f"Shape after deconv_block_{filters}_stride1_0: {deconv_layers.shape}")

        deconv_layers = ConvolutionalBlock(
            filters=shape // 4,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_1"
        )(deconv_layers)
        print(f"Shape after deconv_block_{filters}_stride1_1: {deconv_layers.shape}")

        if config.decoder_conv_localpath:
            deconv_layers = DecoderTransposeBlock(
                filters=filters,
                activation=config.act_func,
                name=f"transpose_{filters}"
            )(deconv_layers)
            print(f"Shape after transpose_{filters}: {deconv_layers.shape}")
        else:
            deconv_layers = DecoderUpsampleBlock(
                filters=filters, 
                kernel_size=3,
                activation=config.act_func,
                name=f"upsample_{filters}"
            )(deconv_layers)
            print(f"Shape after upsample_{filters}: {deconv_layers.shape}")

        if config.skip_connections:
            skip_conn_1 = EncoderDecoderConnections(
                filters=filters,
                kernel_size=3,
                upsample=False,
                activation=config.act_func,
                name=f"skip_connection_{filters}"
            )(conv_blocks[-1 - i])

            i += 1
            deconv_layers = Concatenate()([skip_conn_1, deconv_layers])
            print(f"Shape after concatenating skip connection {i}: {deconv_layers.shape}")

    return deconv_layers

def model_local_path_2(config, inputs):
    # [First path]

    conv_layers = inputs
    conv_blocks = []

    for filters in config.enc_filters:
        
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stride1_0"
        )(conv_layers)
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stride1_1"
        )(conv_layers)

        conv_blocks.append(conv_layers)
        print(f"Shape after conv_block_{filters}_stride1: {conv_layers.shape}")

        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=2,
            activation=config.act_func,
            name=f"down_conv_block_{filters}"
        )(conv_layers)
        print(f"Shape after down_conv_block_{filters}: {conv_layers.shape}")
    conv_proj = ConvProjection(
        config.conv_projection,#config.transformer.projection_dim,
        config.transformer.projection_dim,
        num_patches=config.transformer.num_patches, #512
        name='conv_projection'
    )(conv_layers)
    print(f"Shape after ConvProjection: {conv_proj.shape}")
    # conv_proj = ConvProjection(
    #     reshape_dim=config.reshape_dim,
    #     projection_dim=config.transformer.projection_dim,
    #     num_patches=config.transformer.num_patches,
    #     name='conv_projection'
    # )(conv_layers)
    

    transformer_layers_path_1 = []
    # Successive transformer layers
    for idx in range(config.transformer.layers):
        conv_proj = TransformerBlock(
            num_heads=config.transformer.num_heads,
            projection_dim=config.transformer.projection_dim, 
            dropout_rate=config.transformer.dropout_rate, 
            normalization_rate=config.transformer.normalization_rate, 
            transformer_units=config.transformer.units,
            activation='relu',
            name=f"transformer_block_{idx}"
        )(conv_proj)
        transformer_layers_path_1.append(conv_proj)
        print(f"Shape after transformer_block_{idx}: {conv_proj.shape}")
    dec = config.transformer.patch_size
    decoder_block_cup = DecoderBlockCup(
        target_shape=(
            config.image_height//dec, 
            config.image_width//dec, 
            config.image_depth//dec, 
            config.transformer.projection_dim
        ),
        filters=config.transformer.projection_dim,
        kernel_size=3,
        normalization_rate=config.transformer.normalization_rate,
        upsample=False,
        name=f'decoder_cup_{0}'
    )(conv_proj)
    print(f"Shape after DecoderBlockCup: {decoder_block_cup.shape}")
    deconv_layers = decoder_block_cup

    deconv_layers = ConvolutionalBlock(
        filters=config.dec_filters[0],
        kernel_size=3,
        strides=1,
        activation=config.act_func,
        name=f"deconv_block_{config.dec_filters[0]}_stride1_0"
    )(deconv_layers)
    print(f"Shape after deconv_block_{config.dec_filters[0]}_stride1_0: {deconv_layers.shape}")


    deconv_layers = ConvolutionalBlock(
        filters=config.dec_filters[0],
        kernel_size=3,
        strides=1,
        activation=config.act_func,
        name=f"deconv_block_{config.dec_filters[0]}_stride1_1"
    )(deconv_layers)
    print(f"Shape after deconv_block_{config.dec_filters[0]}_stride1_1: {deconv_layers.shape}")


    if (config.decoder_conv_localpath):
        deconv_layers = DecoderTransposeBlock(
            filters=config.dec_filters[0],
            activation=config.act_func,
            name=f"transpose_{config.dec_filters[0]}"
        )(deconv_layers)
        print(f"Shape after transpose_{config.dec_filters[0]}: {deconv_layers.shape}")
    
    else:
        deconv_layers = DecoderUpsampleBlock(
            filters=config.dec_filters[0], 
            kernel_size=3,
            activation=config.act_func,
            name=f"upsample_{config.dec_filters[0]}"
        )(deconv_layers)
        print(f"Shape after upsample_{config.dec_filters[0]}: {deconv_layers.shape}")


    if (config.skip_connections):

        skip_conn_1 = EncoderDecoderConnections(
            filters=config.dec_filters[0],
            kernel_size=3,
            upsample=False,
            activation=config.act_func,
            name=f"skip_connection_{config.dec_filters[0]}"
        )(conv_blocks[-1])

        # print("conv block: ", conv_blocks[-1-i].shape, " ", skip_conn_1.shape)
        # print("deconv block: ", deconv_layers.shape)
        deconv_layers = layers.Concatenate()([skip_conn_1, deconv_layers])
        print(f"Shape after concatenating skip connection: {deconv_layers.shape}")

    i = 1

    for filters in config.dec_filters[1:]:
        shape = deconv_layers.shape[-1]

        deconv_layers = ConvolutionalBlock(
            filters=int(shape//2),
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_0"
        )(deconv_layers)
        print(f"Shape after deconv_block_{filters}_stride1_0: {deconv_layers.shape}")


        deconv_layers = ConvolutionalBlock(
            filters=int(shape//4),
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_1"
        )(deconv_layers)
        print(f"Shape after deconv_block_{filters}_stride1_1: {deconv_layers.shape}")


        if (config.decoder_conv_localpath):
            deconv_layers = DecoderTransposeBlock(
                filters=filters,
                activation=config.act_func,
                name=f"transpose_{filters}"
            )(deconv_layers)
            print(f"Shape after transpose_{filters}: {deconv_layers.shape}")
        else:
            deconv_layers = DecoderUpsampleBlock(
                filters=filters, 
                kernel_size=3,
                activation=config.act_func,
                name=f"upsample_{filters}"
            )(deconv_layers)
            print(f"Shape after upsample_{filters}: {deconv_layers.shape}")

        if (config.skip_connections):

            skip_conn_1 = EncoderDecoderConnections(
                filters=filters,
                kernel_size=3,
                upsample=False,
                activation=config.act_func,
                name=f"skip_connection_{filters}"
            )(conv_blocks[-1-i])

            # print("conv block: ", conv_blocks[-1-i].shape, " ", skip_conn_1.shape)
            # print("deconv block: ", deconv_layers.shape)
            i += 1
            deconv_layers = layers.Concatenate()([skip_conn_1, deconv_layers])
            print(f"Shape after concatenating skip connection {i}: {deconv_layers.shape}")

    return deconv_layers





def build_model(config):
    # Here I have an input size of 64x64x64x1
    inputs = Input(shape=config.image_size)

    # Data augmentation
    data_aug = None
    if (config.data_augmentation):
        data_aug = Keras3DAugmentation(
            12,
            config.image_width,
            config.image_height,
            config.image_channels,
            name='data_aug'
        )(inputs)
    else:
        data_aug = inputs

    local_path = model_local_path_2(config, data_aug)

    segmentation_head = DecoderSegmentationHead(
        filters=config.n_classes,
        kernel_size=1,
        name="segmentation_head"
    )(local_path)  # (head)

    return Model(inputs, segmentation_head)


    
def main():
    config = get_config_local_path_96()  # get_config_test()
    model = build_model(config)
    model.summary()

    tf.keras.utils.plot_model(
        model,
        to_file='test_model.png',
        show_shapes=True,
        show_dtype=True,
        show_layer_names=True,
        rankdir="TB",
        expand_nested=False,
        dpi=96,
    )


if __name__ == "__main__":
    main()