DATA = {
 'apple scab': ('Olive or dark scabby spots.', 'Remove fallen infected leaves; seek local advice on registered fungicides.', 'Prune for airflow and use resistant cultivars.'),
 'black rot': ('Dark lesions or rotting fruit.', 'Remove infected fruit and dead plant material.', 'Sanitize tools and improve airflow.'),
 'cedar apple rust': ('Orange or yellow leaf spots.', 'Remove heavily affected material where practical; seek local disease management advice.', 'Choose resistant cultivars and manage nearby alternate hosts where appropriate.'),
 'powdery mildew': ('White powdery patches.', 'Remove heavily infected leaves and seek advice on suitable registered treatments.', 'Improve airflow and avoid overcrowding.'),
 'cercospora leaf spot gray leaf spot': ('Gray rectangular leaf lesions.', 'Consult an agricultural specialist about disease pressure and treatment.', 'Rotate crops and use resistant hybrids.'),
 'common rust': ('Rust-colored pustules.', 'Monitor spread and consult local crop protection guidance.', 'Use resistant hybrids.'),
 'northern leaf blight': ('Long gray-green or tan lesions.', 'Seek local advice on management if disease is spreading.', 'Rotate crops and use resistant hybrids.'),
 'esca (black measles)': ('Striped discoloration and vine decline.', 'Consult a viticulture specialist; established trunk disease is difficult to cure.', 'Protect pruning wounds and sanitize tools.'),
 'leaf blight (isariopsis leaf spot)': ('Brown leaf lesions.', 'Remove infected debris and seek local advice.', 'Improve airflow and avoid prolonged leaf wetness.'),
 'haunglongbing (citrus greening)': ('Asymmetric mottling and poor fruit quality.', 'Contact local plant health authorities for confirmation; no curative treatment is established.', 'Use certified planting material and follow local psyllid management guidance.'),
 'bacterial spot': ('Small dark or water-soaked spots.', 'Remove severely affected material; consult local guidance on bacterial disease management.', 'Use clean seed and avoid overhead irrigation.'),
 'early blight': ('Brown spots with concentric rings.', 'Remove affected lower leaves and consult local advice on registered fungicides.', 'Rotate crops, mulch and water at soil level.'),
 'late blight': ('Water-soaked dark lesions, sometimes white growth.', 'Seek prompt agricultural advice; isolate affected plants and avoid moving infected material.', 'Use resistant varieties and reduce leaf wetness.'),
 'leaf scorch': ('Purple or brown spots and scorched margins.', 'Remove infected debris and improve airflow.', 'Use healthy planting stock and avoid overhead watering.'),
 'leaf mold': ('Yellow upper-leaf patches and olive growth underneath.', 'Improve ventilation and remove heavily affected leaves.', 'Reduce humidity and use resistant varieties.'),
 'septoria leaf spot': ('Small circular spots with pale centers.', 'Remove affected lower leaves and infected debris.', 'Mulch, rotate crops and avoid splashing water.'),
 'spider mites two-spotted spider mite': ('Fine stippling and sometimes webbing.', 'Inspect leaf undersides; seek advice on biological control or registered mite treatments.', 'Monitor regularly and conserve natural enemies.'),
 'target spot': ('Brown circular lesions with rings.', 'Remove infected debris and consult local crop protection guidance.', 'Improve airflow and rotate crops.'),
 'tomato mosaic virus': ('Mosaic mottling and distorted leaves.', 'Isolate suspected plants and seek confirmation; no curative treatment is established.', 'Use clean seed and disinfect tools.'),
 'tomato yellow leaf curl virus': ('Upward curling and yellowing of young leaves.', 'Seek confirmation and local whitefly management advice; no curative treatment is established.', 'Use resistant varieties and clean planting material.'),
 'healthy': ('No specific disease predicted.', 'No disease treatment indicated by this scan; inspect plants regularly.', 'Maintain suitable watering, nutrition and hygiene.')
}
def describe(label):
    crop, disease = label.split('___',1)
    crop = crop.replace('_',' ').strip()
    disease = disease.replace('_',' ').strip()
    symptoms,treatment,prevention = DATA.get(disease.lower(), ('Inspect for visible symptoms.', 'Seek local agricultural advice.', 'Maintain plant hygiene.'))
    return dict(crop=crop,disease=disease.title(),symptoms=symptoms,treatment=treatment,prevention=prevention)
