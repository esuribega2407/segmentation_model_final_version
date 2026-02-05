"""
Modelo compatible con Keras 3.x
Versión corregida de model_autoatention_v2.py con inicialización adecuada de capas custom
"""
import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.layers import Dropout

# Importar bloques básicos de Keras
from tensorflow.keras.layers import (
    Conv3D, BatchNormalization, Activation, UpSampling3D,
    Concatenate, Add, Reshape, Dense, LayerNormalization,
    MultiHeadAttention, Dropout
)


class ConvolutionalBlock(layers.Layer):
    """Bloque convolucional 3D básico - Compatible Keras 3.x"""
    def __init__(self, filters, kernel_size=3, strides=1, activation='relu', **kwargs):
        super(ConvolutionalBlock, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.activation_name = activation
        
        self.conv = Conv3D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='same',
            use_bias=False
        )
        self.act = Activation(activation)
    
    def call(self, inputs, training=None):
        x = self.conv(inputs)
        x = self.act(x)
        return x
    
    def get_config(self):
        config = super(ConvolutionalBlock, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'strides': self.strides,
            'activation': self.activation_name
        })
        return config


class ConvProjection(layers.Layer):
    """Proyección de volumen 3D a patches para transformer - Compatible Keras 3.x"""
    def __init__(self, num_patches, projection_dim, **kwargs):
        super(ConvProjection, self).__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        
        self.reshape = Reshape((num_patches, projection_dim))
    
    def call(self, inputs, training=None):
        # inputs: (batch, h, w, d, channels)
        batch_size = tf.shape(inputs)[0]
        x = self.reshape(inputs)
        return x
    
    def get_config(self):
        config = super(ConvProjection, self).get_config()
        config.update({
            'num_patches': self.num_patches,
            'projection_dim': self.projection_dim
        })
        return config


class TransformerBlock(layers.Layer):
    """Bloque Transformer con Multi-Head Attention - Compatible Keras 3.x"""
    def __init__(self, num_heads, projection_dim, dropout_rate=0.1, 
                 normalization_rate=1e-6, transformer_units=None, 
                 activation='relu', **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.projection_dim = projection_dim
        self.dropout_rate = dropout_rate
        self.normalization_rate = normalization_rate
        self.transformer_units = transformer_units or [projection_dim * 3, projection_dim]
        self.activation_name = activation
        
        # Attention layer
        self.attention = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=projection_dim // num_heads,
            dropout=dropout_rate
        )
        
        # Normalization layers
        self.norm1 = LayerNormalization(epsilon=normalization_rate)
        self.norm2 = LayerNormalization(epsilon=normalization_rate)
        
        # MLP layers
        self.mlp = []
        for units in self.transformer_units:
            self.mlp.append(Dense(units))
            self.mlp.append(Activation(activation))
            self.mlp.append(Dropout(dropout_rate))
        
        self.dropout = Dropout(dropout_rate)
    
    def call(self, inputs, training=None):
        # Multi-head attention
        attn_output = self.attention(inputs, inputs, training=training)
        attn_output = self.dropout(attn_output, training=training)
        out1 = self.norm1(inputs + attn_output)
        
        # MLP
        mlp_output = out1
        for layer in self.mlp:
            if isinstance(layer, Dropout):
                mlp_output = layer(mlp_output, training=training)
            else:
                mlp_output = layer(mlp_output)
        
        return self.norm2(out1 + mlp_output)
    
    def get_config(self):
        config = super(TransformerBlock, self).get_config()
        config.update({
            'num_heads': self.num_heads,
            'projection_dim': self.projection_dim,
            'dropout_rate': self.dropout_rate,
            'normalization_rate': self.normalization_rate,
            'transformer_units': self.transformer_units,
            'activation': self.activation_name
        })
        return config


class DecoderBlockCup(layers.Layer):
    """Bloque decoder que convierte patches transformer de vuelta a volumen 3D - Compatible Keras 3.x"""
    def __init__(self, target_shape, filters, kernel_size=3, 
                 normalization_rate=1e-6, upsample=False, **kwargs):
        super(DecoderBlockCup, self).__init__(**kwargs)
        self.target_shape = target_shape
        self.filters = filters
        self.kernel_size = kernel_size
        self.normalization_rate = normalization_rate
        self.upsample_flag = upsample
        
        # Reshape back to 3D
        self.reshape = Reshape(target_shape)
        
        # Convolutional layers
        self.conv = Conv3D(filters, kernel_size, padding='same')
        self.norm = LayerNormalization(epsilon=normalization_rate)
        self.act = Activation('relu')
    
    def call(self, inputs, training=None):
        x = self.reshape(inputs)
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x
    
    def get_config(self):
        config = super(DecoderBlockCup, self).get_config()
        config.update({
            'target_shape': self.target_shape,
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'normalization_rate': self.normalization_rate,
            'upsample': self.upsample_flag
        })
        return config


class DecoderUpsampleBlock(layers.Layer):
    """Bloque de upsampling para decoder - Compatible Keras 3.x"""
    def __init__(self, filters, kernel_size=3, activation='relu', **kwargs):
        super(DecoderUpsampleBlock, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.activation_name = activation
        
        self.upsample = UpSampling3D(size=(2, 2, 2))
        self.conv = Conv3D(filters, kernel_size, padding='same')
        self.act = Activation(activation)
    
    def call(self, inputs, training=None):
        x = self.upsample(inputs)
        x = self.conv(x)
        x = self.act(x)
        return x
    
    def get_config(self):
        config = super(DecoderUpsampleBlock, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'activation': self.activation_name
        })
        return config


class DecoderTransposeBlock(layers.Layer):
    """Bloque de transpose convolution para decoder - Compatible Keras 3.x"""
    def __init__(self, filters, activation='relu', **kwargs):
        super(DecoderTransposeBlock, self).__init__(**kwargs)
        self.filters = filters
        self.activation_name = activation
        
        self.transpose_conv = layers.Conv3DTranspose(
            filters, kernel_size=2, strides=2, padding='same'
        )
        self.act = Activation(activation)
    
    def call(self, inputs, training=None):
        x = self.transpose_conv(inputs)
        x = self.act(x)
        return x
    
    def get_config(self):
        config = super(DecoderTransposeBlock, self).get_config()
        config.update({
            'filters': self.filters,
            'activation': self.activation_name
        })
        return config


class EncoderDecoderConnections(layers.Layer):
    """Conexiones skip entre encoder y decoder - Compatible Keras 3.x"""
    def __init__(self, filters, kernel_size=3, upsample=False, activation='relu', **kwargs):
        super(EncoderDecoderConnections, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.upsample_flag = upsample
        self.activation_name = activation
        
        self.conv = Conv3D(filters, kernel_size, padding='same')
        self.act = Activation(activation)
    
    def call(self, inputs, training=None):
        x = self.conv(inputs)
        x = self.act(x)
        return x
    
    def get_config(self):
        config = super(EncoderDecoderConnections, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'upsample': self.upsample_flag,
            'activation': self.activation_name
        })
        return config


class DecoderSegmentationHead(layers.Layer):
    """Cabeza final de segmentación - Compatible Keras 3.x"""
    def __init__(self, filters, kernel_size=1, **kwargs):
        super(DecoderSegmentationHead, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        
        self.conv = Conv3D(filters, kernel_size, padding='same', activation='softmax')
    
    def call(self, inputs, training=None):
        return self.conv(inputs)
    
    def get_config(self):
        config = super(DecoderSegmentationHead, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size
        })
        return config


###############     Arquitectura Mejorada    ########################

def model_local_path_2(config, inputs):
    """Path local con encoder-transformer-decoder"""
    
    conv_layers = inputs
    conv_blocks = []

    # ENCODER
    for filters in config.enc_filters:
        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stride1_0"
        )(conv_layers)
        conv_layers = BatchNormalization()(conv_layers)

        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"conv_block_{filters}_stride1_1"
        )(conv_layers)
        conv_layers = BatchNormalization()(conv_layers)

        conv_blocks.append(conv_layers)

        conv_layers = ConvolutionalBlock(
            filters=filters,
            kernel_size=3,
            strides=2,
            activation=config.act_func,
            name=f"down_conv_block_{filters}"
        )(conv_layers)
        conv_layers = BatchNormalization()(conv_layers)

    # TRANSFORMER
    conv_proj = ConvProjection(
        num_patches=config.transformer.num_patches,
        projection_dim=config.transformer.projection_dim,
        name='conv_projection'
    )(conv_layers)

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

    # DECODER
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
        name=f'decoder_cup_0'
    )(conv_proj)
    
    deconv_layers = decoder_block_cup

    deconv_layers = ConvolutionalBlock(
        filters=config.dec_filters[0],
        kernel_size=3,
        strides=1,
        activation=config.act_func,
        name=f"deconv_block_{config.dec_filters[0]}_stride1_0"
    )(deconv_layers)
    deconv_layers = BatchNormalization()(deconv_layers)

    deconv_layers = ConvolutionalBlock(
        filters=config.dec_filters[0],
        kernel_size=3,
        strides=1,
        activation=config.act_func,
        name=f"deconv_block_{config.dec_filters[0]}_stride1_1"
    )(deconv_layers)
    deconv_layers = BatchNormalization()(deconv_layers)

    # Upsampling
    if config.decoder_conv_localpath:
        deconv_layers = DecoderTransposeBlock(
            filters=config.dec_filters[0],
            activation=config.act_func,
            name=f"transpose_{config.dec_filters[0]}"
        )(deconv_layers)
    else:
        deconv_layers = DecoderUpsampleBlock(
            filters=config.dec_filters[0], 
            kernel_size=3,
            activation=config.act_func,
            name=f"upsample_{config.dec_filters[0]}"
        )(deconv_layers)

    # Skip connections
    if config.skip_connections:
        skip_conn_1 = EncoderDecoderConnections(
            filters=config.dec_filters[0],
            kernel_size=3,
            upsample=False,
            activation=config.act_func,
            name=f"skip_connection_{config.dec_filters[0]}"
        )(conv_blocks[-1])
        deconv_layers = Concatenate()([skip_conn_1, deconv_layers])

    # Resto del decoder
    i = 1
    for filters in config.dec_filters[1:]:
        shape = deconv_layers.shape[-1]

        deconv_layers = ConvolutionalBlock(
            filters=shape//2,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_0"
        )(deconv_layers)
        deconv_layers = BatchNormalization()(deconv_layers)

        deconv_layers = ConvolutionalBlock(
            filters=shape//4,
            kernel_size=3,
            strides=1,
            activation=config.act_func,
            name=f"deconv_block_{filters}_stride1_1"
        )(deconv_layers)
        deconv_layers = BatchNormalization()(deconv_layers)

        if config.decoder_conv_localpath:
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

        if config.skip_connections:
            skip_conn_1 = EncoderDecoderConnections(
                filters=filters,
                kernel_size=3,
                upsample=False,
                activation=config.act_func,
                name=f"skip_connection_{filters}"
            )(conv_blocks[-1-i])
            i += 1
            deconv_layers = Concatenate()([skip_conn_1, deconv_layers])

    return deconv_layers


def build_model(config):
    """Construir modelo completo - Compatible Keras 3.x"""
    inputs = Input(shape=config.image_size, name='input')

    # Sin data augmentation por ahora (puede causar problemas)
    data_aug = inputs

    local_path = model_local_path_2(config, data_aug)

    segmentation_head = DecoderSegmentationHead(
        filters=config.n_classes,
        kernel_size=1,
        name="segmentation_head"
    )(local_path)

    model = Model(inputs, segmentation_head, name='SegmentationModel_Keras3')
    return model


def main():
    """Test del modelo"""
    from model.config import get_config_efftrans
    
    config = get_config_efftrans()
    model = build_model(config)
    
    print(f"✅ Modelo construido exitosamente")
    print(f"   Parámetros: {model.count_params():,}")
    print(f"   Input shape: {config.image_size}")
    print(f"   Output shape: (batch, {config.image_height}, {config.image_width}, {config.image_depth}, {config.n_classes})")


if __name__ == "__main__":
    main()
