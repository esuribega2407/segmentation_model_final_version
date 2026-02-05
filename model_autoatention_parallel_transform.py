import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.layers import Dropout
# import tensorflow_addons as tfa  # Descontinuado, incompatible con TF 2.20
from model.blocks import *
from model import config

class ConvolutionalBlock(layers.Layer):
    def __init__(self, filters, kernel_size, strides, activation='leaky_relu', padding='same', **kwargs):
        super(ConvolutionalBlock, self).__init__(**kwargs)
        self.conv = layers.Conv3D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            kernel_initializer='he_normal'
        )
        self.bn = layers.BatchNormalization()
        self.activation = layers.Activation(activation)

    def call(self, inputs):
        x = self.conv(inputs)
        x = self.bn(x)
        return self.activation(x)

class EfficientTransformerBlock(layers.Layer):
    def __init__(self, num_heads, projection_dim, dropout_rate, normalization_rate, transformer_units, max_seq_len, activation='leaky_relu', **kwargs):
        super(EfficientTransformerBlock, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.projection_dim = projection_dim
        self.dropout_rate = dropout_rate
        self.normalization_rate = normalization_rate
        self.transformer_units = transformer_units
        self.max_seq_len = max_seq_len

        if activation == 'leaky_relu':
            activation_fn = tf.nn.leaky_relu
        elif activation == 'elu':
            activation_fn = tf.nn.elu
        else:
            activation_fn = tf.nn.relu

        self.activation_fn = activation_fn

        self.ln1 = layers.LayerNormalization(epsilon=self.normalization_rate)
        self.mha = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.projection_dim // self.num_heads,
            dropout=self.dropout_rate
        )
        self.ln2 = layers.LayerNormalization(epsilon=self.normalization_rate)
        self.mlp = tf.keras.Sequential([
            layers.Dense(units, activation=self.activation_fn) for units in self.transformer_units
        ])
        self.dropout = layers.Dropout(self.dropout_rate)

        # Embeddings posicionales
        self.positional_embedding = layers.Embedding(
            input_dim=self.max_seq_len,
            output_dim=self.projection_dim
        )

    def call(self, inputs):
        # inputs shape: (batch_size, seq_len, projection_dim)
        seq_len = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        positions = self.positional_embedding(positions)
        x = inputs + positions

        x = self.ln1(x)
        attn_output = self.mha(query=x, value=x, key=x)
        x = attn_output + x  # Conexión residual
        x = self.ln2(x)
        x = self.mlp(x)
        x = self.dropout(x)
        return x + attn_output  # Conexión residual

# Función para aplicar el bloque de transformador eficiente

def apply_efficient_transformer_to_conv_features(conv_features, filters, config, stage_idx):
    # Obtener la forma de las características convolucionales
    batch_size = tf.shape(conv_features)[0]
    H, W, D, C = conv_features.shape[1:]

    # Reestructurar las características en una secuencia
    seq_len = H * W * D
    x = layers.Reshape((seq_len, C))(conv_features)

    # Proyección lineal
    projection_dim = filters
    x = layers.Dense(projection_dim)(x)

    # Aplicar el bloque de transformador eficiente
    num_heads = config.transformer.num_heads_per_stage[stage_idx]
    x = EfficientTransformerBlock(
        num_heads=num_heads,
        projection_dim=projection_dim,
        dropout_rate=config.transformer.dropout_rate,
        normalization_rate=config.transformer.normalization_rate,
        transformer_units=[
            projection_dim * 2,
            projection_dim
        ],
        max_seq_len=seq_len,
        activation=config.act_func,
        name=f"efficient_transformer_block_{stage_idx}"
    )(x)

    # Reestructurar de vuelta a las dimensiones espaciales
    x = layers.Reshape((H, W, D, filters))(x)
    return x

class DecoderUpsampleBlock(layers.Layer):
    def __init__(self, filters, kernel_size=3, strides=(1, 1, 1), activation='leaky_relu', **kwargs):
        super(DecoderUpsampleBlock, self).__init__(**kwargs)
        self.upsample = layers.UpSampling3D(size=(2, 2, 2))
        self.conv = layers.Conv3D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='same',
            kernel_initializer='he_normal'
        )
        self.bn = layers.BatchNormalization()
        self.activation = layers.Activation(activation)

    def call(self, inputs):
        x = self.upsample(inputs)
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class DecoderSegmentationHead(layers.Layer):
    def __init__(self, filters, activation='softmax', kernel_size=1, strides=(1, 1, 1), **kwargs):
        super(DecoderSegmentationHead, self).__init__(**kwargs)
        self.conv = layers.Conv3D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='same',
            kernel_initializer='he_normal'
        )
        self.activation = layers.Activation(activation, dtype='float32')

    def call(self, inputs):
        x = self.conv(inputs)
        x = self.activation(x)
        return x

# Función actualizada model_with_efftrans

def model_with_efftrans(config, inputs):
    conv_layers = inputs
    conv_blocks = []

    for idx, filters in enumerate(config.enc_filters):
        # Bloques convolucionales
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stage{idx}_0"
        )(conv_layers)
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stage{idx}_1"
        )(conv_layers)

        # **Almacenar para conexiones de salto antes del downsampling**
        skip_connection = conv_layers
        conv_blocks.append(skip_connection)

        # Reducción de muestra (Downsampling)
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=2,
            activation=config.act_func,
            name=f"down_conv_block_{filters}_stage{idx}"
        )(conv_layers)

        # Aplicar el bloque de transformador eficiente
        H, W, D, C = conv_layers.shape[1:]
        seq_len = H * W * D
        if seq_len <= config.transformer.max_seq_len:
            transformer_output = apply_efficient_transformer_to_conv_features(conv_layers, filters, config, idx)
            # Fusionar las salidas
            conv_layers = layers.Add(name=f"fusion_conv_trans_stage{idx}")([conv_layers, transformer_output])

    # Decodificador
    deconv_layers = conv_layers

    for i, filters in enumerate(config.dec_filters):
        # Upsampling
        deconv_layers = DecoderUpsampleBlock(
            filters=filters,
            kernel_size=3,
            activation=config.act_func,
            name=f"decoder_upsample_block_{filters}_stage{i}"
        )(deconv_layers)

        # Conexiones de salto (skip connections)
        if config.skip_connections and (len(conv_blocks) - i - 1) >= 0:
            skip_connection = conv_blocks[len(conv_blocks) - i - 1]

            # Ajustar canales si es necesario
            if deconv_layers.shape[-1] != skip_connection.shape[-1]:
                skip_connection = layers.Conv3D(
                    filters=deconv_layers.shape[-1],
                    kernel_size=1,
                    strides=1,
                    padding='same',
                    name=f"skip_conv_adjust_{filters}_stage{i}"
                )(skip_connection)

            # **Concatenar las conexiones de salto**
            deconv_layers = layers.Concatenate(name=f"concat_skip_{filters}_stage{i}")([deconv_layers, skip_connection])

        # Bloques convolucionales después de la concatenación
        deconv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stage{i}_0"
        )(deconv_layers)
        deconv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stage{i}_1"
        )(deconv_layers)

    return deconv_layers



def model_local_path_96(config, inputs):
    conv_layers = inputs
    conv_blocks = []

    for idx, filters in enumerate(config.enc_filters):
        # Ruta convolucional
        conv_path = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stage{idx}_0"
        )(conv_layers)
        conv_path = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stage{idx}_1"
        )(conv_path)

        # Ruta del transformador
        transformer_path = apply_transformer_to_conv_features(conv_layers, filters, config, idx)

        # Fusionar rutas convolucional y de transformador
        fused_layers = layers.Add(name=f"fuse_conv_trans_stage{idx}")([conv_path, transformer_path])

        conv_blocks.append(fused_layers)

        # Reducción de muestra para la siguiente etapa
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=2,
            activation=config.act_func,
            name=f"down_conv_block_{filters}_stage{idx}"
        )(fused_layers)

    # Iniciar el decodificador
    deconv_layers = conv_layers

    # Iterar sobre los filtros del decodificador
    for i, filters in enumerate(config.dec_filters):
        # Upsampling
        deconv_layers = DecoderUpsampleBlock(
            filters=filters,
            kernel_size=3,
            strides=(1, 1, 1),
            activation=config.act_func,
            name=f"decoder_upsample_block_{filters}_stage{i}"
        )(deconv_layers)

        # Conexiones de salto (skip connections)
        if config.skip_connections and (len(conv_blocks) - i - 1) >= 0:
            skip_connection = conv_blocks[len(conv_blocks) - i - 1]

            # Ajustar dimensiones si es necesario
            if deconv_layers.shape[1:] != skip_connection.shape[1:]:
                # Podemos agregar una capa de convolución 1x1 para ajustar los canales si es necesario
                skip_connection = layers.Conv3D(
                    filters=filters,
                    kernel_size=1,
                    strides=1,
                    padding='same',
                    name=f"skip_conv_adjust_{filters}_stage{i}"
                )(skip_connection)

            # Fusionar con la conexión de salto
            deconv_layers = layers.Concatenate(name=f"concat_skip_{filters}_stage{i}")([deconv_layers, skip_connection])

        # Bloques convolucionales después de la concatenación
        deconv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stage{i}_0"
        )(deconv_layers)
        deconv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stage{i}_1"
        )(deconv_layers)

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
            filters=shape/2,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_0"
        )(deconv_layers)
        print(f"Shape after deconv_block_{filters}_stride1_0: {deconv_layers.shape}")


        deconv_layers = ConvolutionalBlock(
            filters=shape/4,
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

    local_path = model_with_efftrans(config, data_aug)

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