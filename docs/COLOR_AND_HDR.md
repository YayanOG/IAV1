# Colorimetría, Pipeline 10-Bit y HDR (`docs/COLOR_AND_HDR.md`)

El manejo preciso del color y el rango dinámico es fundamental en **IAV1** porque las decisiones de `Delta-QP` dependen de la sensibilidad real del ojo humano en distintas luminancias físicas (medidas en $\text{cd/m}^2$ o **nits**).

---

## 1. Pipeline Interno Estricto de 10 Bits

- **Por qué 10 bits incluso para fuentes SDR de 8 bits:**
  En 8 bits solo existen 219 niveles de luminancia útiles en rango estudio (`16..235`). En degradados oscuros o cielos suaves, la cuantización provoca **banding** visible. Al elevar el flujo interno a **10 bits (`yuv420p10le`, rango estudio `64..940`)**, el codificador SVT-AV1 dispone de 4x más precisión en los coeficientes de transformada y predicción intra/inter, reduciendo drásticamente el banding sin inflar el tamaño del archivo.
- **Reducción desde 12 bits:**
  Cuando la fuente es de 12 bits (`yuv420p12le`), `plan_pixel_pipeline` aplica dithering por difusión de error (`scale=flags=accurate_rnd+full_chroma_int:sws_dither=ed`) antes de entregar `yuv420p10le` a SVT-AV1. Si se requiere archivo maestro sin pérdida de profundidad, `--archival-12bit` enruta a `libaom-av1`.

---

## 2. Curvas Electro-Ópticas: BT.709 vs PQ vs HLG

En `src/gpu_analyzer/hdr_norm.py`, IAV1 normaliza el plano de luma $Y$ al rango $[0, 1]$ respetando rango estudio (`tv`) o completo (`pc`) y luego aplica la función de transferencia correspondiente:

| Estándar | Función de Transferencia | Conversión a Nits Físicos | Espacio Perceptual en IAV1 |
| :--- | :--- | :--- | :--- |
| **SDR (BT.709 / BT.1886)** | Gamma $\approx 2.4$ | $\text{nits} = 100 \cdot E^{2.4}$ | Conserva espaciado BT.709; protege sombras $0.03 \le Y \le 0.30$. |
| **HDR10 (SMPTE ST 2084 / PQ)** | EOTF absoluta ($0\text{–}10\,000$ nits) | Ecuación ST 2084 (`pq_eotf_to_nits`) | PQ ya sigue la curva de sensibilidad al contraste de Barten; protege sombras físicas de $0.015$ a $25$ nits. |
| **HLG (ARIB STD-B67)** | Híbrida cuadrática/logarítmica | OETF inversa + OOTF ($\gamma = 1.2$ a $1000$ nits) | Se remapea a espacio perceptual PQ normalizado a $1000$ nits para evaluar sombras de forma uniforme con HDR10. |

---

## 3. Metadatos Estáticos y Dinámicos (`HDR10+` y `Dolby Vision`)

1. **HDR10 Estático:**
   `ColorInspector` extrae `MasteringDisplayInfo` (primarios G/B/R, punto blanco WP y luminancia máx/mín en nits) y `ContentLightLevel` (`MaxCLL`, `MaxFALL`), inyectándolos mediante `--mastering-display`, `--content-light` y `--enable-hdr 1`.
2. **HDR10+ (SMPTE ST 2094-40):**
   Si `has_hdr10_plus` es verdadero, `extract_hdr10plus_json` demuxa el bitstream y ejecuta `hdr10plus_tool.exe extract` para obtener el JSON por fotograma. Si `SvtAv1EncApp` soporta `--hdr10plus-json`, se adjunta; de lo contrario, se emite advertencia y se conserva HDR10 estático.
3. **Dolby Vision Perfil 10.1:**
   `extract_dolby_vision_rpu` invoca `dovi_tool.exe -m 2 extract-rpu` para convertir metadatos RPU de perfiles 7 u 8 al Modo 2 compatible con AV1 Perfil 10.1 (`--dolby-vision-rpu` cuando `libdovi` está compilado en `SvtAv1EncApp`).
4. **Advertencia sobre Dolby Vision Perfil 7 (FEL):**
   Los discos UHD Blu-ray con Perfil 7 pueden incluir una *Full Enhancement Layer* (FEL) de 12 bits. El estándar AV1 Perfil 10.1 es estrictamente monocapa y **no puede retener la capa FEL sin pérdida**. IAV1 detecta `dv_profile == 7`, emite una advertencia explícita al usuario, extrae el RPU y conserva de forma segura la capa base HDR10 de 10 bits.
