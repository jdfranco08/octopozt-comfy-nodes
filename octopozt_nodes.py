"""
Octopozt Custom Nodes for ComfyUI / ComfyDeploy
Reemplaza BrandIdentityAnalyzer + ProductToAds_Manual
Usa Claude (Anthropic) para generar el production brief
Luego llama a Gemini para generar la imagen
"""

import anthropic
import google.generativeai as genai
import json
import base64
import requests
import numpy as np
import torch
from PIL import Image
import io


# ─────────────────────────────────────────────────
# NODO 1: OctopoztBrandAnalyzer
# Genera el brand kit JSON a partir del nombre + URL
# ─────────────────────────────────────────────────

class OctopoztBrandAnalyzer:
    """
    Genera un brand kit completo en JSON a partir del nombre de la marca
    y opcionalmente una URL. Equivalente a BrandIdentityAnalyzer pero
    controlado 100% por Octopozt.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "brand_name": ("STRING", {"default": "Mi Marca"}),
                "anthropic_api_key": ("STRING", {"default": ""}),
            },
            "optional": {
                "brand_url": ("STRING", {"default": ""}),
                "brand_description": ("STRING", {"default": "", "multiline": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("brand_kit_json", "status")
    FUNCTION = "analyze"
    CATEGORY = "Octopozt"

    BRAND_ANALYZER_PROMPT = """You are an expert brand strategist. Generate a comprehensive brand identity JSON for the brand provided.

The JSON must include:
- brand_info: name, tagline, category, positioning, vision, mission, origin_story
- brand_values: core_values, brand_promise, differentiators, non_negotiables
- target_audience: demographics (age_range, gender, income_level), psychographics (lifestyle, values, behavior)
- tone_of_voice: personality_traits, communication_style, language_register, preferred_structures, avoid, emotional_temperature, tone_dos, tone_donts
- visual_identity: logo (usage_rules, lockup_behavior), color_system (primary_colors, secondary_colors, color_usage_rules), typography (primary_font, secondary_font, weights, spacing, hierarchy), layout_principles (grid_system, white_space_ratio, image_vs_text_balance, cta_placement, alignment)
- photography: style (keywords, camera_feel, pose_guidelines, casting_attitude), technical (lighting, contrast, grain, depth_of_field, color_grading)
- campaign_guidelines: visual_tone, preferred_locations, contexts, model_casting (age_range, diversity, attitude), product_presentation (hero_visibility, styling_approach, avoid), motion_rules (pacing, transitions)
- brand_behavior: do_dont (visual_dos, visual_donts, copy_dos, copy_donts), immutability (must_remain, can_evolve, test_zone)
- channel_expression: digital (tone_adjustment, content_ratio, platform_behavior for Instagram/TikTok/Website)
- compliance: no_discount_messaging, no_pricing_on_ads, no_competitor_mentions, no_medical_claims

Return ONLY valid JSON. No markdown, no explanation."""

    def analyze(self, brand_name, anthropic_api_key, brand_url="", brand_description=""):
        try:
            client = anthropic.Anthropic(api_key=anthropic_api_key)

            user_content = f"Brand name: {brand_name}"
            if brand_url:
                user_content += f"\nBrand URL: {brand_url}"
            if brand_description:
                user_content += f"\nAdditional context: {brand_description}"

            message = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=4096,
                messages=[
                    {
                        "role": "user",
                        "content": f"{self.BRAND_ANALYZER_PROMPT}\n\n{user_content}"
                    }
                ]
            )

            brand_kit_json = message.content[0].text.strip()
            # Limpiar markdown si viene envuelto en ```json
            if brand_kit_json.startswith("```"):
                brand_kit_json = brand_kit_json.split("```")[1]
                if brand_kit_json.startswith("json"):
                    brand_kit_json = brand_kit_json[4:]
                brand_kit_json = brand_kit_json.strip()

            # Validar que es JSON válido
            json.loads(brand_kit_json)

            return (brand_kit_json, f"✅ Brand kit generado para {brand_name}")

        except Exception as e:
            return ("{}", f"❌ Error: {str(e)}")


# ─────────────────────────────────────────────────
# NODO 2: OctopoztAdGenerator
# El corazón — reemplaza ProductToAds_Manual
# Recibe imágenes + brand kit + objetivo
# Genera el production brief con Claude
# Genera la imagen con Gemini
# ─────────────────────────────────────────────────

class OctopoztAdGenerator:
    """
    Genera un ad completo usando:
    1. Claude para crear el production brief (estilo NanoBanana)
    2. Gemini Pro Image para renderizar la imagen final
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "brand_kit_json": ("STRING", {"default": "{}"}),
                "objective": (["Awareness", "Conversion", "Engagement", "Retention"],),
                "aspect_ratio": (["4:5", "1:1", "9:16", "16:9", "3:4"],),
                "quality": (["2K", "4K"],),
                "anthropic_api_key": ("STRING", {"default": ""}),
                "gemini_api_key": ("STRING", {"default": ""}),
                "variant": (["A", "B"],),
            },
            "optional": {
                "product_image": ("IMAGE",),
                "talent_image": ("IMAGE",),
                "pose_ref_image": ("IMAGE",),
                "brand_kit_from_url": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "production_brief_json", "log")
    FUNCTION = "generate"
    CATEGORY = "Octopozt"

    SYSTEM_PROMPT = """You are an expert creative director and production brief generator for advertising campaigns.
Your job is to analyze a brand kit, campaign objective, and reference images, and generate an ultra-detailed production brief in JSON format — ready to be sent directly to an image generation model.
You must think like a high-end commercial photographer, art director, and copywriter simultaneously.
Output ONLY valid JSON. No markdown, no explanation, no text outside the JSON."""

    def tensor_to_base64(self, tensor):
        """Convierte tensor de ComfyUI a base64 para enviar a Gemini"""
        if tensor is None:
            return None
        # ComfyUI tensors: [batch, H, W, C] float32 0-1
        img_array = (tensor[0].numpy() * 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def base64_to_tensor(self, base64_str):
        """Convierte base64 de respuesta Gemini a tensor ComfyUI"""
        img_data = base64.b64decode(base64_str)
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
        img_array = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(img_array).unsqueeze(0)  # [1, H, W, C]

    def generate(self, brand_kit_json, objective, aspect_ratio, quality,
                 anthropic_api_key, gemini_api_key, variant,
                 product_image=None, talent_image=None, pose_ref_image=None,
                 brand_kit_from_url=""):
        log = []
        try:
            # 1. GENERAR PRODUCTION BRIEF CON CLAUDE
            log.append("🧠 Generando production brief con Claude...")

            client = anthropic.Anthropic(api_key=anthropic_api_key)

            user_prompt = f"""Generate ONE production brief for advertising image VARIANT {variant}.

BRAND KIT:
{brand_kit_json}

CAMPAIGN OBJECTIVE: {objective}
FORMAT: {aspect_ratio}
QUALITY: {quality}
VARIANT: {variant} — {"Focus on aspirational lifestyle context" if variant == "A" else "Focus on product hero close-up"}

Product image provided: {"YES" if product_image is not None else "NO"}
Talent image provided: {"YES" if talent_image is not None else "NO"}
Pose reference provided: {"YES" if pose_ref_image is not None else "NO"}

Return a single production brief JSON following the NanoBanana schema with these sections:
_agency_internal_notes, scene_production_params (with talent_identity_lock), scene, camera_perspective, subject, product_integration, lighting_design, color_grading, constraints.

The prompt field must be a single detailed string combining all visual elements — this string will be sent directly to Gemini image generation."""

            message = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=3000,
                messages=[
                    {"role": "user", "content": user_prompt}
                ],
                system=self.SYSTEM_PROMPT
            )

            brief_json_str = message.content[0].text.strip()
            # Limpiar markdown si viene envuelto en ```json
            if brief_json_str.startswith("```"):
                brief_json_str = brief_json_str.split("```")[1]
                if brief_json_str.startswith("json"):
                    brief_json_str = brief_json_str[4:]
                brief_json_str = brief_json_str.strip()
            brief = json.loads(brief_json_str)
            log.append("✅ Production brief generado")

            # 2. GENERAR IMAGEN CON GEMINI
            log.append("🎨 Generando imagen con Gemini...")

            genai.configure(api_key=gemini_api_key)
            model = genai.GenerativeModel("gemini-2.0-flash-preview-image-generation")

            # Construir el prompt final
            final_prompt = brief.get("prompt", str(brief))

            # Preparar partes del mensaje (texto + imágenes opcionales)
            parts = [final_prompt]

            if product_image is not None:
                product_b64 = self.tensor_to_base64(product_image)
                parts.append({
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": product_b64
                    }
                })

            if talent_image is not None:
                talent_b64 = self.tensor_to_base64(talent_image)
                parts.append({
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": talent_b64
                    }
                })

            response = model.generate_content(
                parts,
                generation_config=genai.GenerationConfig(
                    response_modalities=["image", "text"]
                )
            )

            # Extraer imagen de la respuesta
            image_tensor = None
            for part in response.candidates[0].content.parts:
                if hasattr(part, "inline_data") and part.inline_data:
                    image_tensor = self.base64_to_tensor(part.inline_data.data)
                    log.append("✅ Imagen generada con Gemini")
                    break

            if image_tensor is None:
                raise Exception("Gemini no devolvió imagen")

            final_log = "\n".join(log)
            return (image_tensor, brief_json_str, final_log)

        except Exception as e:
            log.append(f"❌ Error: {str(e)}")
            # Retornar imagen negra en caso de error
            blank = torch.zeros(1, 512, 512, 3)
            return (blank, "{}", "\n".join(log))


# ─────────────────────────────────────────────────
# REGISTRO DE NODOS
# ─────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "OctopoztBrandAnalyzer": OctopoztBrandAnalyzer,
    "OctopoztAdGenerator": OctopoztAdGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OctopoztBrandAnalyzer": "🐙 Brand Analyzer",
    "OctopoztAdGenerator": "🐙 Ad Generator",
}
