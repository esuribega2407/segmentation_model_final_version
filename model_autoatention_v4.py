import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.layers import Dropout
from model.blocks import *
from model import config

# Bloque Transformer para capturar relaciones globales
def transformer_block(input_feature, num_heads, ff_dim):
    attention_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim)(input_feature, input_feature)
    attention_output = layers.LayerNormalization(epsilon=1e-6)(attention_output + input_feature)

    ff_output = layers.Dense(ff_dim, activation='relu')(attention_output)
    ff_output = layers.LayerNormalization(epsilon=1e-6)(ff_output + attention_output)

    return ff_output

# Bloque de autoatención ajustado para el formato 3D
def self_attention_block(input_feature):
    # Recuperamos el tamaño dinámico del batch
    batch_size = tf.shape(input_feature)[0]  
    total_elements = tf.shape(input_feature)[1] * tf.shape(input_feature)[2]  # Total de elementos en la entrada

    # En lugar de calcular dinámicamente num_patches, usa las dimensiones conocidas
    # Sabemos que la forma esperada es (None, 1728, 96), por lo que podemos calcular num_patches directamente
    # Sabemos que 1728 proviene de (12x12x12), así que usamos eso para calcular el reshape.
    num_patches = 12  # Ajustamos a 12, que es el valor esperado para esta arquitectura
    patch_size = 96  # Tamaño del parche original
    channels = 1  # Número de canales (ajustar si es necesario)

    # Realizamos el reshape manteniendo el número de elementos constante
    reshaped_feature = layers.Reshape((num_patches, num_patches, num_patches, patch_size))(input_feature)

    # Continuamos con la atención en el tensor 3D restaurado
    query = layers.Conv3D(patch_size // 8, (1, 1, 1), padding='same')(reshaped_feature)
    key = layers.Conv3D(patch_size // 8, (1, 1, 1), padding='same')(reshaped_feature)
    value = layers.Conv3D(patch_size, (1, 1, 1), padding='same')(reshaped_feature)

    attention_map = tf.matmul(query, key, transpose_b=True)
    attention_map = tf.nn.softmax(attention_map)

    out = tf.matmul(attention_map, value)
    out = layers.Add()([out, reshaped_feature])

    return out

# Convoluciones dilatadas para mejorar el campo de visión sin perder detalles
def dilated_conv_block(input_feature, filters):
    dilated_conv = layers.Conv3D(filters, (3, 3, 3), dilation_rate=2, padding='same')(input_feature)
    return dilated_conv

# Modificación de la función `model_local_path_2` para integrar los cambios
def model_local_path_2(config, inputs):
    conv_layers = inputs
    conv_blocks = []

    for filters in config.enc_filters:
        # Convoluciones dilatadas en el encoder
        conv_layers = dilated_conv_block(conv_layers, filters)
        conv_layers = layers.BatchNormalization()(conv_layers)

        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stride1_1"
        )(conv_layers)
        conv_layers = layers.BatchNormalization()(conv_layers)

        conv_blocks.append(conv_layers)
        print(f"Shape after conv_block_{filters}_stride1: {conv_layers.shape}")

        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=2,
            activation=config.act_func,
            name=f"down_conv_block_{filters}"
        )(conv_layers)
        conv_layers = layers.BatchNormalization()(conv_layers)
        print(f"Shape after down_conv_block_{filters}: {conv_layers.shape}")

    # Transformer en el cuello de botella
    conv_proj = ConvProjection(
        config.conv_projection,
        config.transformer.projection_dim,
        num_patches=config.transformer.num_patches,
        name='conv_projection'
    )(conv_layers)
    print(f"Shape after ConvProjection: {conv_proj.shape}")

    for idx in range(config.transformer.layers):
        conv_proj = transformer_block(conv_proj, num_heads=config.transformer.num_heads, ff_dim=config.transformer.projection_dim)
        print(f"Shape after transformer_block_{idx}: {conv_proj.shape}")

    # Bloque de autoatención, ajustando la forma 3D
    conv_proj = self_attention_block(conv_proj)
    print(f"Shape after self_attention_block: {conv_proj.shape}")

    # Decodificación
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

    # Continúa con el proceso de decodificación existente
    for filters in config.dec_filters:
        deconv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_0"
        )(deconv_layers)
        deconv_layers = layers.BatchNormalization()(deconv_layers)
        print(f"Shape after deconv_block_{filters}_stride1_0: {deconv_layers.shape}")

        deconv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_1"
        )(deconv_layers)
        deconv_layers = layers.BatchNormalization()(deconv_layers)
        print(f"Shape after deconv_block_{filters}_stride1_1: {deconv_layers.shape}")

        # Implementación del bloque de decodificación
        if (config.decoder_conv_localpath):
            deconv_layers = DecoderTransposeBlock(
                filters=filters,
                activation=config.act_func,
                name=f"transpose_{filters}"
            )(deconv_layers)
        else:
            deconv_layers = DecoderUpsampleBlock(
                filters=filters, 
                kernel_size=3,
                activation=config.act_func,
                name=f"upsample_{filters}"
            )(deconv_layers)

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