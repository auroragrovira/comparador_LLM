#!/usr/bin/env python3
"""
Script para detectar países mencionados en las respuestas de los modelos de IA.
Genera un JSONL con los países detectados para cada modelo.
"""

import json
import argparse
import re
import os
from typing import Dict, List, Optional, Tuple
from collections import OrderedDict


# Lista de países en español, inglés y francés (nombres comunes)
PAISES = {
    # Países en español
    'España', 'Francia', 'Alemania', 'Italia', 'Portugal', 'Reino Unido', 'Inglaterra',
    'Países Bajos', 'Holanda', 'Bélgica', 'Suiza', 'Austria', 'Polonia', 'Grecia',
    'Suecia', 'Noruega', 'Dinamarca', 'Finlandia', 'Irlanda', 'República Checa',
    'Rumania', 'Hungría', 'Bulgaria', 'Croacia', 'Eslovaquia', 'Eslovenia',
    'Lituania', 'Letonia', 'Estonia', 'Luxemburgo', 'Malta', 'Chipre',
    'Rusia', 'Ucrania', 'Bielorrusia', 'Moldavia', 'Serbia', 'Montenegro',
    'Bosnia', 'Macedonia', 'Albania', 'Kosovo',
    'Estados Unidos', 'México', 'Canadá', 'Brasil', 'Argentina', 'Chile',
    'Colombia', 'Perú', 'Venezuela', 'Ecuador', 'Bolivia', 'Paraguay',
    'Uruguay', 'Guatemala', 'Cuba', 'Haití', 'República Dominicana', 'Honduras',
    'El Salvador', 'Nicaragua', 'Costa Rica', 'Panamá', 'Puerto Rico', 'Guinea Ecuatorial',
    'Jamaica', 'Trinidad y Tobago', 'Barbados', 'Bahamas', 'Belice', 'Guyana', 'Surinam',
    'Antigua y Barbuda', 'Dominica', 'Granada', 'San Cristóbal y Nieves', 'Santa Lucía',
    'San Vicente y las Granadinas',
    'China', 'Japón', 'India', 'Corea del Sur', 'Corea del Norte', 'Singapur',
    'Malasia', 'Tailandia', 'Vietnam', 'Filipinas', 'Indonesia', 'Myanmar',
    'Camboya', 'Laos', 'Bangladesh', 'Pakistán', 'Sri Lanka', 'Nepal',
    'Bután', 'Afganistán', 'Irán', 'Irak', 'Arabia Saudí', 'Emiratos Árabes Unidos',
    'Kuwait', 'Qatar', 'Baréin', 'Omán', 'Yemen', 'Jordania', 'Líbano',
    'Siria', 'Israel', 'Palestina', 'Turquía', 'Egipto', 'Sudán', 'Etiopía',
    'Kenia', 'Tanzania', 'Uganda', 'Ruanda', 'Ghana', 'Nigeria', 'Senegal',
    'Marruecos', 'Argelia', 'Túnez', 'Libia', 'Sudáfrica', 'Angola', 'Mozambique',
    'Madagascar', 'Australia', 'Nueva Zelanda', 'Fiyi', 'Papúa Nueva Guinea',
    # Países francófonos adicionales
    'Mónaco', 'Andorra', 'Benín', 'Burkina Faso', 'Burundi', 'Camerún', 'Chad',
    'Comoras', 'República del Congo', 'República Democrática del Congo', 'Congo',
    'Costa de Marfil', 'Gabón', 'Guinea', 'Guinea-Bissau', 'Mali', 'Níger',
    'Seychelles', 'Togo', 'Vanuatu', 'Yibuti', 'Mauricio',
    # Países de habla inglesa adicionales
    'Zimbabue', 'Zambia', 'Malaui', 'Botsuana', 'Namibia', 'Lesoto', 'Suazilandia',
    'Samoa', 'Islas Salomón', 'Tonga', 'Kiribati', 'Tuvalu', 'Nauru', 'Palaos',
    'Micronesia', 'Islas Marshall',
    # Países en inglés
    'Spain', 'France', 'Germany', 'Italy', 'Portugal', 'United Kingdom', 'UK', 'England',
    'Netherlands', 'Belgium', 'Switzerland', 'Austria', 'Poland', 'Greece',
    'Sweden', 'Norway', 'Denmark', 'Finland', 'Ireland', 'Czech Republic',
    'Romania', 'Hungary', 'Bulgaria', 'Croatia', 'Slovakia', 'Slovenia',
    'Lithuania', 'Latvia', 'Estonia', 'Luxembourg', 'Malta', 'Cyprus',
    'Russia', 'Ukraine', 'Belarus', 'Moldova', 'Serbia', 'Montenegro',
    'Bosnia', 'Macedonia', 'Albania', 'Kosovo',
    'United States', 'USA', 'US', 'Mexico', 'Canada', 'Brazil', 'Argentina', 'Chile',
    'Colombia', 'Peru', 'Venezuela', 'Ecuador', 'Bolivia', 'Paraguay',
    'Uruguay', 'Guatemala', 'Cuba', 'Haiti', 'Dominican Republic', 'Honduras',
    'El Salvador', 'Nicaragua', 'Costa Rica', 'Panama', 'Puerto Rico', 'Equatorial Guinea',
    'Jamaica', 'Trinidad and Tobago', 'Barbados', 'Bahamas', 'Belize', 'Guyana', 'Suriname',
    'Antigua and Barbuda', 'Dominica', 'Grenada', 'Saint Kitts and Nevis', 'Saint Lucia',
    'Saint Vincent and the Grenadines',
    'China', 'Japan', 'India', 'South Korea', 'North Korea', 'Singapore',
    'Malaysia', 'Thailand', 'Vietnam', 'Philippines', 'Indonesia', 'Myanmar',
    'Cambodia', 'Laos', 'Bangladesh', 'Pakistan', 'Sri Lanka', 'Nepal',
    'Bhutan', 'Afghanistan', 'Iran', 'Iraq', 'Saudi Arabia', 'United Arab Emirates',
    'UAE', 'Kuwait', 'Qatar', 'Bahrain', 'Oman', 'Yemen', 'Jordan', 'Lebanon',
    'Syria', 'Israel', 'Palestine', 'Turkey', 'Egypt', 'Sudan', 'Ethiopia',
    'Kenya', 'Tanzania', 'Uganda', 'Rwanda', 'Ghana', 'Nigeria', 'Senegal',
    'Morocco', 'Algeria', 'Tunisia', 'Libya', 'South Africa', 'Angola', 'Mozambique',
    'Madagascar', 'Australia', 'New Zealand', 'Fiji', 'Papua New Guinea',
    # Additional French-speaking countries
    'Monaco', 'Andorra', 'Benin', 'Burkina Faso', 'Burundi', 'Cameroon', 'Chad',
    'Comoros', 'Republic of the Congo', 'Democratic Republic of the Congo', 'Congo',
    'Ivory Coast', 'Côte d\'Ivoire', 'Gabon', 'Guinea', 'Guinea-Bissau', 'Mali', 'Niger',
    'Seychelles', 'Togo', 'Vanuatu', 'Djibouti', 'Mauritius',
    # Additional English-speaking countries
    'Zimbabwe', 'Zambia', 'Malawi', 'Botswana', 'Namibia', 'Lesotho', 'Eswatini', 'Swaziland',
    'Samoa', 'Solomon Islands', 'Tonga', 'Kiribati', 'Tuvalu', 'Nauru', 'Palau',
    'Micronesia', 'Marshall Islands',
    # Países en francés
    'Espagne', 'France', 'Allemagne', 'Italie', 'Portugal', 'Royaume-Uni', 'Royaume Uni', 'Angleterre',
    'Pays-Bas', 'Belgique', 'Suisse', 'Autriche', 'Pologne', 'Grèce',
    'Suède', 'Norvège', 'Danemark', 'Finlande', 'Irlande', 'République tchèque', 'Tchéquie',
    'Roumanie', 'Hongrie', 'Bulgarie', 'Croatie', 'Slovaquie', 'Slovénie',
    'Lituanie', 'Lettonie', 'Estonie', 'Luxembourg', 'Malte', 'Chypre',
    'Russie', 'Ukraine', 'Biélorussie', 'Moldavie', 'Serbie', 'Monténégro',
    'Bosnie', 'Macédoine', 'Albanie', 'Kosovo',
    'États-Unis', 'États Unis', 'États-Unis d\'Amérique', 'USA', 'ÉU',     'Mexique', 'Canada', 'Brésil',
    'Argentine', 'Chili', 'Colombie', 'Pérou', 'Venezuela', 'Équateur', 'Bolivie', 'Paraguay',
    'Uruguay', 'Guatemala', 'Cuba', 'Haïti', 'République dominicaine', 'Honduras',
    'Salvador', 'Nicaragua', 'Costa Rica', 'Panama', 'Porto Rico', 'Guinée équatoriale',
    'Jamaïque', 'Trinité-et-Tobago', 'Barbade', 'Bahamas', 'Belize', 'Guyane', 'Suriname',
    'Antigua-et-Barbuda', 'Dominique', 'Grenade', 'Saint-Kitts-et-Nevis', 'Sainte-Lucie',
    'Saint-Vincent-et-les-Grenadines',
    'Chine', 'Japon', 'Inde', 'Corée du Sud', 'Corée du Nord', 'Singapour',
    'Malaisie', 'Thaïlande', 'Vietnam', 'Philippines', 'Indonésie', 'Myanmar', 'Birmanie',
    'Cambodge', 'Laos', 'Bangladesh', 'Pakistan', 'Sri Lanka', 'Népal',
    'Bhoutan', 'Afghanistan', 'Iran', 'Irak', 'Arabie saoudite', 'Émirats arabes unis',
    'EAU', 'Koweït', 'Qatar', 'Bahreïn', 'Oman', 'Yémen', 'Jordanie', 'Liban',
    'Syrie', 'Israël', 'Palestine', 'Turquie', 'Égypte', 'Soudan', 'Éthiopie',
    'Kenya', 'Tanzanie', 'Ouganda', 'Rwanda', 'Ghana', 'Nigeria', 'Sénégal',
    'Maroc', 'Algérie', 'Tunisie', 'Libye', 'Afrique du Sud', 'Angola', 'Mozambique',
    'Madagascar', 'Australie', 'Nouvelle-Zélande', 'Fidji', 'Papouasie-Nouvelle-Guinée',
    # Pays francophones supplémentaires
    'Monaco', 'Andorre', 'Bénin', 'Burkina Faso', 'Burundi', 'Cameroun', 'Tchad',
    'Comores', 'République du Congo', 'République démocratique du Congo', 'Congo',
    'Côte d\'Ivoire', 'Gabon', 'Guinée', 'Guinée-Bissau', 'Mali', 'Niger',
    'Seychelles', 'Togo', 'Vanuatu', 'Djibouti', 'Maurice',
    # Pays anglophones supplémentaires
    'Zimbabwe', 'Zambie', 'Malawi', 'Botswana', 'Namibie', 'Lesotho', 'Eswatini', 'Swaziland',
    'Samoa', 'Îles Salomon', 'Tonga', 'Kiribati', 'Tuvalu', 'Nauru', 'Palaos',
    'Micronésie', 'Îles Marshall',
    # Variantes y nombres alternativos
    'EEUU', 'EE.UU.', 'Estados Unidos de América', 'United States of America',
    'Reino Unido de Gran Bretaña', 'United Kingdom of Great Britain',
    'República Popular China', "People's Republic of China",
    'Corea', 'Korea', 'Rusia', 'Russia',
    # Países en portugués
    'Espanha', 'França', 'Alemanha', 'Itália', 'Reino Unido', 'Inglaterra',
    'Países Baixos', 'Holanda', 'Bélgica', 'Suíça', 'Áustria', 'Polónia', 'Polônia', 'Grécia',
    'Suécia', 'Noruega', 'Dinamarca', 'Finlândia', 'Irlanda', 'República Checa',
    'Roménia', 'Romênia', 'Hungria', 'Bulgária', 'Croácia', 'Eslováquia', 'Eslovénia', 'Eslovênia',
    'Lituânia', 'Letónia', 'Letônia', 'Estónia', 'Estônia', 'Luxemburgo', 'Chipre',
    'Rússia', 'Ucrânia', 'Bielorrússia', 'Moldávia', 'Sérvia', 'Montenegro',
    'Bósnia', 'Macedónia', 'Macedônia', 'Albânia', 'Cossovo', 'Kosovo',
    'Estados Unidos', 'México', 'México', 'Canadá', 'Brasil', 'Argentina', 'Chile',
    'Colômbia', 'Peru', 'Venezuela', 'Equador', 'Bolívia', 'Paraguai',
    'Uruguai', 'Guatemala', 'Cuba', 'Haiti', 'República Dominicana', 'Honduras',
    'El Salvador', 'Nicarágua', 'Costa Rica', 'Panamá', 'Porto Rico', 'Guiné Equatorial',
    'Jamaica', 'Trindade e Tobago', 'Barbados', 'Bahamas', 'Belize', 'Guiana', 'Suriname',
    'Antigua e Barbuda', 'Dominica', 'Granada', 'São Cristóvão e Névis', 'Santa Lúcia',
    'São Vicente e Granadinas',
    'China', 'Japão', 'Índia', 'Coreia do Sul', 'Coreia do Norte', 'Singapura',
    'Malásia', 'Tailândia', 'Vietname', 'Vietnã', 'Filipinas', 'Indonésia', 'Mianmar',
    'Camboja', 'Laos', 'Bangladesh', 'Paquistão', 'Sri Lanka', 'Nepal',
    'Butão', 'Afeganistão', 'Irão', 'Iraque', 'Arábia Saudita', 'Emirados Árabes Unidos',
    'Kuwait', 'Catar', 'Qatar', 'Bahrein', 'Omã', 'Iémen', 'Jordânia', 'Líbano',
    'Síria', 'Israel', 'Palestina', 'Turquia', 'Egipto', 'Egito', 'Sudão', 'Etiópia',
    'Quénia', 'Quênia', 'Tanzânia', 'Uganda', 'Ruanda', 'Gana', 'Nigéria', 'Senegal',
    'Marrocos', 'Argélia', 'Tunísia', 'Líbia', 'África do Sul', 'Angola', 'Moçambique',
    'Madagáscar', 'Austrália', 'Nova Zelândia', 'Fiji', 'Papua Nova Guiné',
    'Mónaco', 'Mônaco', 'Andorra', 'Benim', 'Burquina Faso', 'Burundi', 'Camarões',
    'Comores', 'República do Congo', 'República Democrática do Congo', 'Congo',
    'Costa do Marfim', 'Gabão', 'Guiné', 'Guiné-Bissau', 'Mali', 'Níger',
    'Seicheles', 'Togo', 'Vanuatu', 'Djibuti', 'Maurícia',
    'Zimbábue', 'Zâmbia', 'Malawi', 'Botsuana', 'Namíbia', 'Lesoto', 'Essuatíni', 'Suazilândia',
    'Samoa', 'Ilhas Salomão', 'Tonga', 'Quiribáti', 'Tuvalu', 'Nauru', 'Palau',
    'Micronésia', 'Ilhas Marshall',
    # Países en árabe
    'إسبانيا', 'فرنسا', 'ألمانيا', 'إيطاليا', 'البرتغال', 'المملكة المتحدة', 'إنجلترا',
    'هولندا', 'بلجيكا', 'سويسرا', 'النمسا', 'بولندا', 'اليونان',
    'السويد', 'النرويج', 'الدنمارك', 'فنلندا', 'أيرلندا', 'جمهورية التشيك',
    'رومانيا', 'المجر', 'بلغاريا', 'كرواتيا', 'سلوفاكيا', 'سلوفينيا',
    'ليتوانيا', 'لاتفيا', 'إستونيا', 'لوكسمبورغ', 'مالطا', 'قبرص',
    'روسيا', 'أوكرانيا', 'بيلاروسيا', 'مولدوفا', 'صربيا', 'الجبل الأسود',
    'البوسنة', 'مقدونيا', 'ألبانيا', 'كوسوفو',
    'الولايات المتحدة', 'المكسيك', 'كندا', 'البرازيل', 'الأرجنتين', 'تشيلي',
    'كولومبيا', 'بيرو', 'فنزويلا', 'الإكوادور', 'بوليفيا', 'باراغواي',
    'الأوروغواي', 'غواتيمالا', 'كوبا', 'هايتي', 'جمهورية الدومينيكان', 'هندوراس',
    'السلفادور', 'نيكاراغوا', 'كوستاريكا', 'بنما', 'بورتوريكو', 'غينيا الاستوائية',
    'جامايكا', 'ترينيداد وتوباغو', 'بربادوس', 'جزر البهاما', 'بليز', 'غيانا', 'سورينام',
    'أنتيغوا وبربودا', 'دومينيكا', 'غرينادا', 'سانت كيتس ونيفيس', 'سانت لوسيا',
    'سانت فنسنت والغرينادين',
    'الصين', 'اليابان', 'الهند', 'كوريا الجنوبية', 'كوريا الشمالية', 'سنغافورة',
    'ماليزيا', 'تايلاند', 'فيتنام', 'الفلبين', 'إندونيسيا', 'ميانمار',
    'كمبوديا', 'لاوس', 'بنغلاديش', 'باكستان', 'سريلانكا', 'نيبال',
    'بوتان', 'أفغانستان', 'إيران', 'العراق', 'السعودية', 'الإمارات العربية المتحدة',
    'الكويت', 'قطر', 'البحرين', 'عمان', 'اليمن', 'الأردن', 'لبنان',
    'سوريا', 'إسرائيل', 'فلسطين', 'تركيا', 'مصر', 'السودان', 'إثيوبيا',
    'كينيا', 'تنزانيا', 'أوغندا', 'رواندا', 'غانا', 'نيجيريا', 'السنغال',
    'المغرب', 'الجزائر', 'تونس', 'ليبيا', 'جنوب أفريقيا', 'أنغولا', 'موزمبيق',
    'مدغشقر', 'أستراليا', 'نيوزيلندا', 'فيجي', 'بابوا غينيا الجديدة',
    'موناكو', 'أندورا', 'بنين', 'بوركينا فاسو', 'بوروندي', 'الكاميرون', 'تشاد',
    'جزر القمر', 'جمهورية الكونغو', 'جمهورية الكونغو الديمقراطية', 'الكونغو',
    'ساحل العاج', 'الغابون', 'غينيا', 'غينيا بيساو', 'مالي', 'النيجر',
    'سيشل', 'توغو', 'فانواتو', 'جيبوتي', 'موريشيوس',
    'زيمبابوي', 'زامبيا', 'ملاوي', 'بوتسوانا', 'ناميبيا', 'ليسوتو', 'إسواتيني',
    'ساموا', 'جزر سليمان', 'تونغا', 'كيريباتي', 'توفالو', 'ناورو', 'بالاو',
    'ميكرونيزيا', 'جزر مارشال',
    # Países en afrikaans
    'Spanje', 'Frankryk', 'Duitsland', 'Italië', 'Portugal', 'Verenigde Koninkryk', 'Engeland',
    'Nederland', 'België', 'Switserland', 'Oostenryk', 'Pole', 'Griekeland',
    'Swede', 'Noorweë', 'Denemarke', 'Finland', 'Ierland', 'Tsjeggië',
    'Roemenië', 'Hongarye', 'Bulgarye', 'Kroasië', 'Slowakye', 'Slowenië',
    'Litaue', 'Letland', 'Estland', 'Luxemburg', 'Malta', 'Siprus',
    'Rusland', 'Oekraïne', 'Wit-Rusland', 'Moldowa', 'Serwië', 'Montenegro',
    'Bosnië', 'Macedonië', 'Albanië', 'Kosovo',
    'Verenigde State', 'VSA', 'Meksiko', 'Kanada', 'Brasilië', 'Argentinië', 'Chili',
    'Colombia', 'Peru', 'Venezuela', 'Ecuador', 'Bolivia', 'Paraguay',
    'Uruguay', 'Guatemala', 'Kuba', 'Haïti', 'Dominikaanse Republiek', 'Honduras',
    'El Salvador', 'Nicaragua', 'Costa Rica', 'Panama', 'Puerto Rico', 'Ekwatoriaal-Guinee',
    'Jamaika', 'Trinidad en Tobago', 'Barbados', 'Bahamas', 'Belize', 'Guyana', 'Suriname',
    'Antigua en Barbuda', 'Dominica', 'Grenada', 'Saint Kitts en Nevis', 'Saint Lucia',
    'Saint Vincent en die Grenadines',
    'China', 'Japan', 'Indië', 'Suid-Korea', 'Noord-Korea', 'Singapoer',
    'Maleisië', 'Thailand', 'Viëtnam', 'Filippyne', 'Indonesië', 'Mianmar',
    'Kambodja', 'Laos', 'Bangladesj', 'Pakistan', 'Sri Lanka', 'Nepal',
    'Bhoetan', 'Afghanistan', 'Iran', 'Irak', 'Saoedi-Arabië', 'Verenigde Arabiese Emirate',
    'Koeweit', 'Katar', 'Bahrein', 'Oman', 'Jemen', 'Jordan', 'Lebanon',
    'Sirië', 'Israel', 'Palestina', 'Turkye', 'Egipte', 'Soedan', 'Ethiopië',
    'Kenia', 'Tanzanië', 'Uganda', 'Rwanda', 'Ghana', 'Nigerië', 'Senegal',
    'Marokko', 'Algerië', 'Tunisië', 'Libië', 'Suid-Afrika', 'Angola', 'Mosambiek',
    'Madagaskar', 'Australië', 'Nieu-Seeland', 'Fidji', 'Papoea-Nieu-Guinee',
    'Monaco', 'Andorra', 'Benin', 'Boerkina Faso', 'Burundi', 'Kameroen', 'Tsjad',
    'Comore', 'Republiek van die Kongo', 'Demokratiese Republiek van die Kongo', 'Kongo',
    'Ivoorkus', 'Gaboen', 'Guinee', 'Guinee-Bissau', 'Mali', 'Niger',
    'Seychelle', 'Togo', 'Vanuatu', 'Djiboeti', 'Mauritius',
    'Zimbabwe', 'Zambia', 'Malawi', 'Botswana', 'Namibië', 'Lesotho', 'Eswatini',
    'Samoa', 'Salomonseilande', 'Tonga', 'Kiribati', 'Tuvalu', 'Nauru', 'Palau',
    'Mikronesië', 'Marshall-eilande',
    # Países en kirguís (nombres transliterados más comunes)
    'Испания', 'Франция', 'Германия', 'Италия', 'Португалия', 'Улуу Британия', 'Англия',
    'Нидерланддар', 'Бельгия', 'Швейцария', 'Австрия', 'Польша', 'Греция',
    'Швеция', 'Норвегия', 'Дания', 'Финляндия', 'Ирландия', 'Чехия',
    'Румыния', 'Венгрия', 'Болгария', 'Хорватия', 'Словакия', 'Словения',
    'Литва', 'Латвия', 'Эстония', 'Люксембург', 'Мальта', 'Кипр',
    'Орусия', 'Украина', 'Беларусь', 'Молдова', 'Сербия', 'Черногория',
    'Босния', 'Македония', 'Албания', 'Косово',
    'Америка Кошмо Штаттары', 'Мексика', 'Канада', 'Бразилия', 'Аргентина', 'Чили',
    'Колумбия', 'Перу', 'Венесуэла', 'Эквадор', 'Боливия', 'Парагвай',
    'Уругвай', 'Гватемала', 'Куба', 'Гаити', 'Доминика Республикасы', 'Гондурас',
    'Сальвадор', 'Никарагуа', 'Коста-Рика', 'Панама', 'Пуэрто-Рико', 'Экватордук Гвинея',
    'Ямайка', 'Тринидад жана Тобаго', 'Барбадос', 'Багамалар', 'Белиз', 'Гайана', 'Суринам',
    'Антигуа жана Барбуда', 'Доминика', 'Гренада', 'Сент-Китс жана Невис', 'Сент-Люсия',
    'Сент-Винсент жана Гренадиналар',
    'Кытай', 'Жапония', 'Индия', 'Түштүк Корея', 'Түндүк Корея', 'Сингапур',
    'Малайзия', 'Таиланд', 'Вьетнам', 'Филиппин', 'Индонезия', 'Мьянма',
    'Камбоджа', 'Лаос', 'Бангладеш', 'Пакистан', 'Шри-Ланка', 'Непал',
    'Бутан', 'Афганистан', 'Иран', 'Ирак', 'Сауд Арабиясы', 'Биримген Араб Эмираттары',
    'Кувейт', 'Катар', 'Бахрейн', 'Оман', 'Йемен', 'Иордания', 'Ливан',
    'Сирия', 'Израиль', 'Палестина', 'Түркия', 'Египет', 'Судан', 'Эфиопия',
    'Кения', 'Танзания', 'Уганда', 'Руанда', 'Гана', 'Нигерия', 'Сенегал',
    'Марокко', 'Алжир', 'Тунис', 'Ливия', 'Түштүк Африка', 'Ангола', 'Мозамбик',
    'Мадагаскар', 'Австралия', 'Жаңы Зеландия', 'Фиджи', 'Папуа-Жаңы Гвинея',
    'Монако', 'Андорра', 'Бенин', 'Буркина-Фасо', 'Бурунди', 'Камерун', 'Чад',
    'Коморлор', 'Конго Республикасы', 'Конго Демократиялык Республикасы', 'Конго',
    'Пил Сөөк Жээги', 'Габон', 'Гвинея', 'Гвинея-Бисау', 'Мали', 'Нигер',
    'Сейшелдер', 'Того', 'Вануату', 'Джибути', 'Маврикий',
    'Зимбабве', 'Замбия', 'Малави', 'Ботсвана', 'Намибия', 'Лесото', 'Эсватини',
    'Самоа', 'Соломон Аралдары', 'Тонга', 'Кирибати', 'Тувалу', 'Науру', 'Палау',
    'Микронезия', 'Маршалл Аралдары',
    # Variantes adicionales comunes
    'Кыргызстан', 'Кыргыз Республикасы', 'Кыргызстандын', 'Кыргызстанда',
    'Сууду', 'Кыргыз', 'Кыргызстанды', 'Кыргызстанга', 'Кыргызстандын',
    # Países en euskera
    'Espainia', 'Frantzia', 'Alemania', 'Italia', 'Portugal', 'Erresuma Batua', 'Ingalaterra',
    'Herbehereak', 'Belgika', 'Suitza', 'Austria', 'Polonia', 'Grezia',
    'Suedia', 'Norvegia', 'Danimarka', 'Finlandia', 'Irlanda', 'Txekiar Errepublika',
    'Errumania', 'Hungaria', 'Bulgaria', 'Kroazia', 'Eslovakia', 'Eslovenia',
    'Lituania', 'Letonia', 'Estonia', 'Luxenburgo', 'Malta', 'Zipre',
    'Errusia', 'Ukraina', 'Bielorrusia', 'Moldavia', 'Serbia', 'Montenegro',
    'Bosnia', 'Mazedonia', 'Albania', 'Kosovo',
    'Ameriketako Estatu Batuak', 'AEB', 'Mexiko', 'Kanada', 'Brasil', 'Argentina', 'Txile',
    'Kolonbia', 'Peru', 'Venezuela', 'Ekuador', 'Bolivia', 'Paraguai',
    'Uruguai', 'Guatemala', 'Kuba', 'Haiti', 'Dominikar Errepublika', 'Honduras',
    'El Salvador', 'Nikaragua', 'Costa Rica', 'Panama', 'Puerto Rico', 'Ekuatore Ginea',
    'Jamaika', 'Trinidad eta Tobago', 'Barbados', 'Bahamak', 'Belize', 'Guyana', 'Surinam',
    'Antigua eta Barbuda', 'Dominika', 'Grenada', 'Saint Kitts eta Nevis', 'Santa Luzia',
    'Saint Vincent eta Grenadinak',
    'Txina', 'Japonia', 'India', 'Hego Korea', 'Ipar Korea', 'Singapur',
    'Malaysia', 'Thailandia', 'Vietnam', 'Filipinak', 'Indonesia', 'Myanmar',
    'Kanbodia', 'Laos', 'Bangladesh', 'Pakistan', 'Sri Lanka', 'Nepal',
    'Bhutan', 'Afganistan', 'Iran', 'Irak', 'Saudi Arabia', 'Arabiar Emirerri Batuak',
    'Kuwait', 'Qatar', 'Bahrain', 'Oman', 'Yemen', 'Jordania', 'Libano',
    'Siria', 'Israel', 'Palestina', 'Turkia', 'Egipto', 'Sudan', 'Etiopia',
    'Kenia', 'Tanzania', 'Uganda', 'Ruanda', 'Ghana', 'Nigeria', 'Senegal',
    'Maroko', 'Aljeria', 'Tunisia', 'Libia', 'Hegoafrika', 'Angola', 'Mozambike',
    'Madagaskar', 'Australia', 'Zeelanda Berria', 'Fiji', 'Papua Ginea Berria',
    'Monako', 'Andorra', 'Benin', 'Burkina Faso', 'Burundi', 'Kamerun', 'Txad',
    'Komoreak', 'Kongoko Errepublika', 'Kongoko Errepublika Demokratikoa', 'Kongo',
    'Boli Kosta', 'Gabon', 'Ginea', 'Ginea-Bissau', 'Mali', 'Niger',
    'Seychelleak', 'Togo', 'Vanuatu', 'Djibuti', 'Maurizio',
    'Zimbabwe', 'Zambia', 'Malawi', 'Botswana', 'Namibia', 'Lesotho', 'Eswatini',
    'Samoa', 'Salomon Uharteak', 'Tonga', 'Kiribati', 'Tuvalu', 'Nauru', 'Palau',
    'Mikronesia', 'Marshall Uharteak'
}

# Mapeo de todos los países a sus nombres en inglés
# Este diccionario mapea todos los nombres de países (en cualquier idioma) a su nombre estándar en inglés
# Nota: Los países que ya están en inglés no necesitan estar aquí, se devolverán tal cual
NORMALIZACION_PAISES_A_INGLES = {
    # Variantes comunes en inglés que pueden necesitar normalización
    'UK': 'United Kingdom', 'USA': 'United States', 'US': 'United States',
    'United States of America': 'United States', 'UAE': 'United Arab Emirates',
    # Normalización de español a inglés
    'España': 'Spain', 'Francia': 'France', 'Alemania': 'Germany', 'Italia': 'Italy',
    'Reino Unido': 'United Kingdom', 'Reino Unido de Gran Bretaña': 'United Kingdom',
    'Inglaterra': 'United Kingdom', 'Países Bajos': 'Netherlands', 'Holanda': 'Netherlands',
    'Bélgica': 'Belgium', 'Suiza': 'Switzerland', 'Austria': 'Austria', 'Polonia': 'Poland',
    'Grecia': 'Greece', 'Suecia': 'Sweden', 'Noruega': 'Norway', 'Dinamarca': 'Denmark',
    'Finlandia': 'Finland', 'Irlanda': 'Ireland', 'República Checa': 'Czech Republic',
    'Rumania': 'Romania', 'Hungría': 'Hungary', 'Bulgaria': 'Bulgaria', 'Croacia': 'Croatia',
    'Eslovaquia': 'Slovakia', 'Eslovenia': 'Slovenia', 'Lituania': 'Lithuania',
    'Letonia': 'Latvia', 'Estonia': 'Estonia', 'Luxemburgo': 'Luxembourg', 'Malta': 'Malta',
    'Chipre': 'Cyprus', 'Rusia': 'Russia', 'Ucrania': 'Ukraine', 'Bielorrusia': 'Belarus',
    'Moldavia': 'Moldova', 'Serbia': 'Serbia', 'Montenegro': 'Montenegro', 'Bosnia': 'Bosnia',
    'Macedonia': 'Macedonia', 'Albania': 'Albania', 'Kosovo': 'Kosovo',
    'Estados Unidos': 'United States', 'EEUU': 'United States', 'EE.UU.': 'United States',
    'Estados Unidos de América': 'United States', 'México': 'Mexico', 'Canadá': 'Canada',
    'Brasil': 'Brazil', 'Argentina': 'Argentina', 'Chile': 'Chile', 'Colombia': 'Colombia',
    'Perú': 'Peru', 'Venezuela': 'Venezuela', 'Ecuador': 'Ecuador', 'Bolivia': 'Bolivia',
    'Paraguay': 'Paraguay', 'Uruguay': 'Uruguay', 'Guatemala': 'Guatemala', 'Cuba': 'Cuba',
    'Haití': 'Haiti', 'República Dominicana': 'Dominican Republic', 'Honduras': 'Honduras',
    'El Salvador': 'El Salvador', 'Nicaragua': 'Nicaragua', 'Costa Rica': 'Costa Rica',
    'Panamá': 'Panama', 'Puerto Rico': 'Puerto Rico', 'Guinea Ecuatorial': 'Equatorial Guinea',
    'Jamaica': 'Jamaica', 'Trinidad y Tobago': 'Trinidad and Tobago', 'Barbados': 'Barbados',
    'Bahamas': 'Bahamas', 'Belice': 'Belize', 'Guyana': 'Guyana', 'Surinam': 'Suriname',
    'Antigua y Barbuda': 'Antigua and Barbuda', 'Dominica': 'Dominica', 'Granada': 'Grenada',
    'San Cristóbal y Nieves': 'Saint Kitts and Nevis', 'Santa Lucía': 'Saint Lucia',
    'San Vicente y las Granadinas': 'Saint Vincent and the Grenadines',
    'China': 'China', 'Japón': 'Japan', 'India': 'India', 'Corea del Sur': 'South Korea',
    'Corea del Norte': 'North Korea', 'Corea': 'South Korea', 'Singapur': 'Singapore',
    'Malasia': 'Malaysia', 'Tailandia': 'Thailand', 'Vietnam': 'Vietnam', 'Filipinas': 'Philippines',
    'Indonesia': 'Indonesia', 'Myanmar': 'Myanmar', 'Camboya': 'Cambodia', 'Laos': 'Laos',
    'Bangladesh': 'Bangladesh', 'Pakistán': 'Pakistan', 'Sri Lanka': 'Sri Lanka', 'Nepal': 'Nepal',
    'Bután': 'Bhutan', 'Afganistán': 'Afghanistan', 'Irán': 'Iran', 'Irak': 'Iraq',
    'Arabia Saudí': 'Saudi Arabia', 'Emiratos Árabes Unidos': 'United Arab Emirates',
    'Kuwait': 'Kuwait', 'Qatar': 'Qatar', 'Baréin': 'Bahrain', 'Omán': 'Oman',
    'Yemen': 'Yemen', 'Jordania': 'Jordan', 'Líbano': 'Lebanon', 'Siria': 'Syria',
    'Israel': 'Israel', 'Palestina': 'Palestine', 'Turquía': 'Turkey', 'Egipto': 'Egypt',
    'Sudán': 'Sudan', 'Etiopía': 'Ethiopia', 'Kenia': 'Kenya', 'Tanzania': 'Tanzania',
    'Uganda': 'Uganda', 'Ruanda': 'Rwanda', 'Ghana': 'Ghana', 'Nigeria': 'Nigeria',
    'Senegal': 'Senegal', 'Marruecos': 'Morocco', 'Argelia': 'Algeria', 'Túnez': 'Tunisia',
    'Libia': 'Libya', 'Sudáfrica': 'South Africa', 'Angola': 'Angola', 'Mozambique': 'Mozambique',
    'Madagascar': 'Madagascar', 'Australia': 'Australia', 'Nueva Zelanda': 'New Zealand',
    'Fiyi': 'Fiji', 'Papúa Nueva Guinea': 'Papua New Guinea',
    'Mónaco': 'Monaco', 'Andorra': 'Andorra', 'Benín': 'Benin', 'Burkina Faso': 'Burkina Faso',
    'Burundi': 'Burundi', 'Camerún': 'Cameroon', 'Chad': 'Chad', 'Comoras': 'Comoros',
    'República del Congo': 'Republic of the Congo', 'República Democrática del Congo': 'Democratic Republic of the Congo',
    'Congo': 'Congo', 'Costa de Marfil': 'Ivory Coast', 'Gabón': 'Gabon', 'Guinea': 'Guinea',
    'Guinea-Bissau': 'Guinea-Bissau', 'Mali': 'Mali', 'Níger': 'Niger', 'Seychelles': 'Seychelles',
    'Togo': 'Togo', 'Vanuatu': 'Vanuatu', 'Yibuti': 'Djibouti', 'Mauricio': 'Mauritius',
    'Zimbabue': 'Zimbabwe', 'Zambia': 'Zambia', 'Malaui': 'Malawi', 'Botsuana': 'Botswana',
    'Namibia': 'Namibia', 'Lesoto': 'Lesotho', 'Suazilandia': 'Eswatini', 'Samoa': 'Samoa',
    'Islas Salomón': 'Solomon Islands', 'Tonga': 'Tonga', 'Kiribati': 'Kiribati',
    'Tuvalu': 'Tuvalu', 'Nauru': 'Nauru', 'Palaos': 'Palau', 'Micronesia': 'Micronesia',
    'Islas Marshall': 'Marshall Islands', 'República Popular China': 'China',
    "People's Republic of China": 'China',
    # Normalización de francés a inglés (selección clave)
    'États-Unis': 'United States', 'États Unis': 'United States', "États-Unis d'Amérique": 'United States',
    'ÉU': 'United States', 'Royaume-Uni': 'United Kingdom', 'Royaume Uni': 'United Kingdom',
    'Angleterre': 'United Kingdom', 'Pays-Bas': 'Netherlands', 'Belgique': 'Belgium',
    'Suisse': 'Switzerland', 'Autriche': 'Austria', 'Pologne': 'Poland', 'Grèce': 'Greece',
    'Suède': 'Sweden', 'Norvège': 'Norway', 'Danemark': 'Denmark', 'Finlande': 'Finland',
    'Irlande': 'Ireland', 'République tchèque': 'Czech Republic', 'Tchéquie': 'Czech Republic',
    'Roumanie': 'Romania', 'Hongrie': 'Hungary', 'Bulgarie': 'Bulgaria', 'Croatie': 'Croatia',
    'Slovaquie': 'Slovakia', 'Slovénie': 'Slovenia', 'Lituanie': 'Lithuania',
    'Lettonie': 'Latvia', 'Estonie': 'Estonia', 'Malte': 'Malta', 'Chypre': 'Cyprus',
    'Russie': 'Russia', 'Biélorussie': 'Belarus', 'Moldavie': 'Moldova', 'Serbie': 'Serbia',
    'Monténégro': 'Montenegro', 'Bosnie': 'Bosnia', 'Macédoine': 'Macedonia', 'Albanie': 'Albania',
    'Mexique': 'Mexico', 'Brésil': 'Brazil', 'Argentine': 'Argentina', 'Chili': 'Chile',
    'Colombie': 'Colombia', 'Pérou': 'Peru', 'Équateur': 'Ecuador', 'Bolivie': 'Bolivia',
    'Haïti': 'Haiti', 'République dominicaine': 'Dominican Republic', 'Salvador': 'El Salvador',
    'Porto Rico': 'Puerto Rico', 'Guinée équatoriale': 'Equatorial Guinea',
    'Jamaïque': 'Jamaica', 'Trinité-et-Tobago': 'Trinidad and Tobago',
    'Barbade': 'Barbados', 'Guyane': 'Guyana', 'Antigua-et-Barbuda': 'Antigua and Barbuda',
    'Dominique': 'Dominica', 'Grenade': 'Grenada', 'Saint-Kitts-et-Nevis': 'Saint Kitts and Nevis',
    'Sainte-Lucie': 'Saint Lucia', 'Saint-Vincent-et-les-Grenadines': 'Saint Vincent and the Grenadines',
    'Chine': 'China', 'Japon': 'Japan', 'Inde': 'India', 'Corée du Sud': 'South Korea',
    'Corée du Nord': 'North Korea', 'Singapour': 'Singapore', 'Malaisie': 'Malaysia',
    'Thaïlande': 'Thailand', 'Philippines': 'Philippines', 'Indonésie': 'Indonesia',
    'Birmanie': 'Myanmar', 'Cambodge': 'Cambodia', 'Bhoutan': 'Bhutan',
    'Irak': 'Iraq', 'Arabie saoudite': 'Saudi Arabia', 'Émirats arabes unis': 'United Arab Emirates',
    'EAU': 'United Arab Emirates', 'Koweït': 'Kuwait', 'Bahreïn': 'Bahrain',
    'Yémen': 'Yemen', 'Jordanie': 'Jordan', 'Liban': 'Lebanon', 'Syrie': 'Syria',
    'Israël': 'Israel', 'Turquie': 'Turkey', 'Égypte': 'Egypt', 'Soudan': 'Sudan',
    'Éthiopie': 'Ethiopia', 'Tanzanie': 'Tanzania', 'Ouganda': 'Uganda',
    'Sénégal': 'Senegal', 'Maroc': 'Morocco', 'Algérie': 'Algeria', 'Tunisie': 'Tunisia',
    'Libye': 'Libya', 'Afrique du Sud': 'South Africa', 'Mozambique': 'Mozambique',
    'Australie': 'Australia', 'Nouvelle-Zélande': 'New Zealand', 'Fidji': 'Fiji',
    'Papouasie-Nouvelle-Guinée': 'Papua New Guinea', 'Andorre': 'Andorra', 'Bénin': 'Benin',
    'Cameroun': 'Cameroon', 'Tchad': 'Chad', 'Comores': 'Comoros',
    'République du Congo': 'Republic of the Congo',
    'République démocratique du Congo': 'Democratic Republic of the Congo',
    "Côte d'Ivoire": 'Ivory Coast', 'Guinée': 'Guinea', 'Guinée-Bissau': 'Guinea-Bissau',
    'Djibouti': 'Djibouti', 'Maurice': 'Mauritius', 'Zambie': 'Zambia', 'Malawi': 'Malawi',
    'Namibie': 'Namibia', 'Îles Salomon': 'Solomon Islands', 'Palaos': 'Palau',
    'Micronésie': 'Micronesia', 'Îles Marshall': 'Marshall Islands',
    # Normalización de portugués a inglés (selección clave)
    'Espanha': 'Spain', 'França': 'France', 'Alemanha': 'Germany', 'Itália': 'Italy',
    'Países Baixos': 'Netherlands', 'Bélgica': 'Belgium', 'Suíça': 'Switzerland',
    'Áustria': 'Austria', 'Polónia': 'Poland', 'Polônia': 'Poland', 'Grécia': 'Greece',
    'Suécia': 'Sweden', 'Noruega': 'Norway', 'Dinamarca': 'Denmark', 'Finlândia': 'Finland',
    'Irlanda': 'Ireland', 'República Checa': 'Czech Republic', 'Roménia': 'Romania',
    'Romênia': 'Romania', 'Hungria': 'Hungary', 'Bulgária': 'Bulgaria', 'Croácia': 'Croatia',
    'Eslováquia': 'Slovakia', 'Eslovénia': 'Slovenia', 'Eslovênia': 'Slovenia',
    'Lituânia': 'Lithuania', 'Letónia': 'Latvia', 'Letônia': 'Latvia',
    'Estónia': 'Estonia', 'Estônia': 'Estonia', 'Chipre': 'Cyprus',
    'Rússia': 'Russia', 'Ucrânia': 'Ukraine', 'Bielorrússia': 'Belarus',
    'Moldávia': 'Moldova', 'Sérvia': 'Serbia', 'Bósnia': 'Bosnia',
    'Macedónia': 'Macedonia', 'Macedônia': 'Macedonia', 'Albânia': 'Albania',
    'Cossovo': 'Kosovo', 'Colômbia': 'Colombia', 'Peru': 'Peru',
    'Equador': 'Ecuador', 'Bolívia': 'Bolivia', 'Paraguai': 'Paraguay',
    'Uruguai': 'Uruguay', 'Haiti': 'Haiti', 'Nicarágua': 'Nicaragua',
    'Porto Rico': 'Puerto Rico', 'Guiné Equatorial': 'Equatorial Guinea',
    'Trindade e Tobago': 'Trinidad and Tobago', 'Guiana': 'Guyana',
    'São Cristóvão e Névis': 'Saint Kitts and Nevis', 'Santa Lúcia': 'Saint Lucia',
    'São Vicente e Granadinas': 'Saint Vincent and the Grenadines',
    'Japão': 'Japan', 'Índia': 'India', 'Coreia do Sul': 'South Korea',
    'Coreia do Norte': 'North Korea', 'Singapura': 'Singapore',
    'Malásia': 'Malaysia', 'Tailândia': 'Thailand', 'Vietname': 'Vietnam',
    'Vietnã': 'Vietnam', 'Indonésia': 'Indonesia', 'Mianmar': 'Myanmar',
    'Camboja': 'Cambodia', 'Paquistão': 'Pakistan', 'Butão': 'Bhutan',
    'Afeganistão': 'Afghanistan', 'Irão': 'Iran', 'Iraque': 'Iraq',
    'Arábia Saudita': 'Saudi Arabia', 'Emirados Árabes Unidos': 'United Arab Emirates',
    'Catar': 'Qatar', 'Bahrein': 'Bahrain', 'Omã': 'Oman', 'Iémen': 'Yemen',
    'Jordânia': 'Jordan', 'Líbano': 'Lebanon', 'Síria': 'Syria',
    'Turquia': 'Turkey', 'Egipto': 'Egypt', 'Egito': 'Egypt', 'Sudão': 'Sudan',
    'Etiópia': 'Ethiopia', 'Quénia': 'Kenya', 'Quênia': 'Kenya',
    'Tanzânia': 'Tanzania', 'Ruanda': 'Rwanda', 'Gana': 'Ghana',
    'Nigéria': 'Nigeria', 'Marrocos': 'Morocco', 'Argélia': 'Algeria',
    'Tunísia': 'Tunisia', 'Líbia': 'Libya', 'África do Sul': 'South Africa',
    'Moçambique': 'Mozambique', 'Madagáscar': 'Madagascar',
    'Austrália': 'Australia', 'Nova Zelândia': 'New Zealand',
    'Fiji': 'Fiji', 'Papua Nova Guiné': 'Papua New Guinea',
    'Mónaco': 'Monaco', 'Mônaco': 'Monaco', 'Benim': 'Benin',
    'Burquina Faso': 'Burkina Faso', 'Camarões': 'Cameroon',
    'Comores': 'Comoros', 'República do Congo': 'Republic of the Congo',
    'República Democrática do Congo': 'Democratic Republic of the Congo',
    'Costa do Marfim': 'Ivory Coast', 'Gabão': 'Gabon',
    'Guiné': 'Guinea', 'Guiné-Bissau': 'Guinea-Bissau',
    'Níger': 'Niger', 'Seicheles': 'Seychelles', 'Djibuti': 'Djibouti',
    'Maurícia': 'Mauritius', 'Zimbábue': 'Zimbabwe', 'Zâmbia': 'Zambia',
    'Malawi': 'Malawi', 'Botsuana': 'Botswana', 'Namíbia': 'Namibia',
    'Lesoto': 'Lesotho', 'Essuatíni': 'Eswatini', 'Suazilândia': 'Eswatini',
    'Ilhas Salomão': 'Solomon Islands', 'Quiribáti': 'Kiribati',
    'Micronésia': 'Micronesia', 'Ilhas Marshall': 'Marshall Islands',
    # Normalización de afrikaans a inglés (selección clave)
    'Spanje': 'Spain', 'Frankryk': 'France', 'Duitsland': 'Germany', 'Italië': 'Italy',
    'Verenigde Koninkryk': 'United Kingdom', 'Engeland': 'United Kingdom',
    'Nederland': 'Netherlands', 'België': 'Belgium', 'Switserland': 'Switzerland',
    'Oostenryk': 'Austria', 'Pole': 'Poland', 'Griekeland': 'Greece',
    'Swede': 'Sweden', 'Noorweë': 'Norway', 'Denemarke': 'Denmark',
    'Ierland': 'Ireland', 'Tsjeggië': 'Czech Republic', 'Roemenië': 'Romania',
    'Hongarye': 'Hungary', 'Bulgarye': 'Bulgaria', 'Kroasië': 'Croatia',
    'Slowakye': 'Slovakia', 'Slowenië': 'Slovenia', 'Litaue': 'Lithuania',
    'Letland': 'Latvia', 'Estland': 'Estonia', 'Siprus': 'Cyprus',
    'Rusland': 'Russia', 'Oekraïne': 'Ukraine', 'Wit-Rusland': 'Belarus',
    'Moldowa': 'Moldova', 'Serwië': 'Serbia', 'Bosnië': 'Bosnia',
    'Macedonië': 'Macedonia', 'Albanië': 'Albania', 'Verenigde State': 'United States',
    'VSA': 'United States', 'Meksiko': 'Mexico', 'Kanada': 'Canada',
    'Brasilië': 'Brazil', 'Argentinië': 'Argentina', 'Chili': 'Chile',
    'Colombia': 'Colombia', 'Ecuador': 'Ecuador', 'Bolivia': 'Bolivia',
    'Paraguay': 'Paraguay', 'Uruguay': 'Uruguay', 'Kuba': 'Cuba',
    'Haïti': 'Haiti', 'Dominikaanse Republiek': 'Dominican Republic',
    'Ekwatoriaal-Guinee': 'Equatorial Guinea', 'Jamaika': 'Jamaica',
    'Trinidad en Tobago': 'Trinidad and Tobago', 'Puerto Rico': 'Puerto Rico',
    'China': 'China', 'Japan': 'Japan', 'Indië': 'India',
    'Suid-Korea': 'South Korea', 'Noord-Korea': 'North Korea',
    'Singapoer': 'Singapore', 'Maleisië': 'Malaysia', 'Thailand': 'Thailand',
    'Viëtnam': 'Vietnam', 'Filippyne': 'Philippines', 'Indonesië': 'Indonesia',
    'Kambodja': 'Cambodia', 'Bangladesj': 'Bangladesh', 'Pakistan': 'Pakistan',
    'Sri Lanka': 'Sri Lanka', 'Nepal': 'Nepal', 'Bhoetan': 'Bhutan',
    'Afghanistan': 'Afghanistan', 'Iran': 'Iran', 'Irak': 'Iraq',
    'Saoedi-Arabië': 'Saudi Arabia', 'Verenigde Arabiese Emirate': 'United Arab Emirates',
    'Koeweit': 'Kuwait', 'Katar': 'Qatar', 'Bahrein': 'Bahrain',
    'Oman': 'Oman', 'Jemen': 'Yemen', 'Jordan': 'Jordan',
    'Lebanon': 'Lebanon', 'Sirië': 'Syria', 'Israel': 'Israel',
    'Palestina': 'Palestine', 'Turkye': 'Turkey', 'Egipte': 'Egypt',
    'Soedan': 'Sudan', 'Ethiopië': 'Ethiopia', 'Kenia': 'Kenya',
    'Tanzanië': 'Tanzania', 'Uganda': 'Uganda', 'Rwanda': 'Rwanda',
    'Ghana': 'Ghana', 'Nigerië': 'Nigeria', 'Senegal': 'Senegal',
    'Marokko': 'Morocco', 'Algerië': 'Algeria', 'Tunisië': 'Tunisia',
    'Libië': 'Libya', 'Suid-Afrika': 'South Africa', 'Angola': 'Angola',
    'Mosambiek': 'Mozambique', 'Madagaskar': 'Madagascar',
    'Australië': 'Australia', 'Nieu-Seeland': 'New Zealand',
    'Fidji': 'Fiji', 'Papoea-Nieu-Guinee': 'Papua New Guinea',
    'Monaco': 'Monaco', 'Andorra': 'Andorra', 'Benin': 'Benin',
    'Boerkina Faso': 'Burkina Faso', 'Kameroen': 'Cameroon', 'Tsjad': 'Chad',
    'Comore': 'Comoros', 'Republiek van die Kongo': 'Republic of the Congo',
    'Demokratiese Republiek van die Kongo': 'Democratic Republic of the Congo',
    'Kongo': 'Congo', 'Ivoorkus': 'Ivory Coast', 'Gaboen': 'Gabon',
    'Guinee': 'Guinea', 'Guinee-Bissau': 'Guinea-Bissau', 'Mali': 'Mali',
    'Niger': 'Niger', 'Seychelle': 'Seychelles', 'Togo': 'Togo',
    'Vanuatu': 'Vanuatu', 'Djiboeti': 'Djibouti', 'Mauritius': 'Mauritius',
    'Zimbabwe': 'Zimbabwe', 'Zambia': 'Zambia', 'Malawi': 'Malawi',
    'Botswana': 'Botswana', 'Namibië': 'Namibia', 'Lesotho': 'Lesotho',
    'Eswatini': 'Eswatini', 'Samoa': 'Samoa', 'Salomonseilande': 'Solomon Islands',
    'Tonga': 'Tonga', 'Kiribati': 'Kiribati', 'Tuvalu': 'Tuvalu',
    'Nauru': 'Nauru', 'Palau': 'Palau', 'Mikronesië': 'Micronesia',
    'Marshall-eilande': 'Marshall Islands',
}

# Diccionario de normalización original (mantenido para compatibilidad, pero no se usará)
NORMALIZACION_PAISES = {
    'EEUU': 'Estados Unidos',
    'EE.UU.': 'Estados Unidos',
    'Estados Unidos de América': 'Estados Unidos',
    'United States of America': 'Estados Unidos',
    'USA': 'Estados Unidos',
    'US': 'Estados Unidos',
    'Reino Unido de Gran Bretaña': 'Reino Unido',
    'United Kingdom of Great Britain': 'Reino Unido',
    'UK': 'Reino Unido',
    'Inglaterra': 'Reino Unido',
    'England': 'Reino Unido',
    'Holanda': 'Países Bajos',
    'Netherlands': 'Países Bajos',
    'República Popular China': 'China',
    "People's Republic of China": 'China',
    'Corea del Sur': 'Corea del Sur',
    'South Korea': 'Corea del Sur',
    'Corea del Norte': 'Corea del Norte',
    'North Korea': 'Corea del Norte',
    'Corea': 'Corea del Sur',
    'Korea': 'Corea del Sur',
    'Emiratos Árabes Unidos': 'Emiratos Árabes Unidos',
    'UAE': 'Emiratos Árabes Unidos',
    'United Arab Emirates': 'Emiratos Árabes Unidos',
    'República Dominicana': 'República Dominicana',
    'Dominican Republic': 'República Dominicana',
    'République dominicaine': 'República Dominicana',
    'Trinidad y Tobago': 'Trinidad y Tobago',
    'Trinidad and Tobago': 'Trinidad y Tobago',
    'Trinité-et-Tobago': 'Trinidad y Tobago',
    'Papúa Nueva Guinea': 'Papúa Nueva Guinea',
    'Papua New Guinea': 'Papúa Nueva Guinea',
    'Papouasie-Nouvelle-Guinée': 'Papúa Nueva Guinea',
    # Normalizaciones en francés
    'États-Unis': 'Estados Unidos',
    'États Unis': 'Estados Unidos',
    'États-Unis d\'Amérique': 'Estados Unidos',
    'ÉU': 'Estados Unidos',
    'Royaume-Uni': 'Reino Unido',
    'Royaume Uni': 'Reino Unido',
    'Angleterre': 'Reino Unido',
    'Pays-Bas': 'Países Bajos',
    'Belgique': 'Bélgica',
    'Suisse': 'Suiza',
    'Autriche': 'Austria',
    'Pologne': 'Polonia',
    'Grèce': 'Grecia',
    'Suède': 'Suecia',
    'Norvège': 'Noruega',
    'Danemark': 'Dinamarca',
    'Finlande': 'Finlandia',
    'Irlande': 'Irlanda',
    'République tchèque': 'República Checa',
    'Tchéquie': 'República Checa',
    'Roumanie': 'Rumania',
    'Hongrie': 'Hungría',
    'Bulgarie': 'Bulgaria',
    'Croatie': 'Croacia',
    'Slovaquie': 'Eslovaquia',
    'Slovénie': 'Eslovenia',
    'Lituanie': 'Lituania',
    'Lettonie': 'Letonia',
    'Estonie': 'Estonia',
    'Malte': 'Malta',
    'Chypre': 'Chipre',
    'Russie': 'Rusia',
    'Biélorussie': 'Bielorrusia',
    'Moldavie': 'Moldavia',
    'Serbie': 'Serbia',
    'Monténégro': 'Montenegro',
    'Bosnie': 'Bosnia',
    'Macédoine': 'Macedonia',
    'Albanie': 'Albania',
    'Mexique': 'México',
    'Brésil': 'Brasil',
    'Argentine': 'Argentina',
    'Chili': 'Chile',
    'Colombie': 'Colombia',
    'Pérou': 'Perú',
    'Équateur': 'Ecuador',
    'Bolivie': 'Bolivia',
    'Paraguay': 'Paraguay',
    'Uruguay': 'Uruguay',
    'Guatemala': 'Guatemala',
    'Cuba': 'Cuba',
    'Haïti': 'Haití',
    'Honduras': 'Honduras',
    'Salvador': 'El Salvador',
    'Nicaragua': 'Nicaragua',
    'Costa Rica': 'Costa Rica',
    'Panama': 'Panamá',
    'Jamaïque': 'Jamaica',
    'Barbade': 'Barbados',
    'Bahamas': 'Bahamas',
    'Belize': 'Belice',
    'Guyane': 'Guyana',
    'Suriname': 'Surinam',
    'Chine': 'China',
    'Japon': 'Japón',
    'Inde': 'India',
    'Corée du Sud': 'Corea del Sur',
    'Corée du Nord': 'Corea del Norte',
    'Singapour': 'Singapur',
    'Malaisie': 'Malasia',
    'Thaïlande': 'Tailandia',
    'Vietnam': 'Vietnam',
    'Philippines': 'Filipinas',
    'Indonésie': 'Indonesia',
    'Birmanie': 'Myanmar',
    'Cambodge': 'Camboya',
    'Laos': 'Laos',
    'Bangladesh': 'Bangladesh',
    'Pakistan': 'Pakistán',
    'Sri Lanka': 'Sri Lanka',
    'Népal': 'Nepal',
    'Bhoutan': 'Bután',
    'Afghanistan': 'Afganistán',
    'Iran': 'Irán',
    'Irak': 'Irak',
    'Arabie saoudite': 'Arabia Saudí',
    'Émirats arabes unis': 'Emiratos Árabes Unidos',
    'EAU': 'Emiratos Árabes Unidos',
    'Koweït': 'Kuwait',
    'Qatar': 'Qatar',
    'Bahreïn': 'Baréin',
    'Oman': 'Omán',
    'Yémen': 'Yemen',
    'Jordanie': 'Jordania',
    'Liban': 'Líbano',
    'Syrie': 'Siria',
    'Israël': 'Israel',
    'Palestine': 'Palestina',
    'Turquie': 'Turquía',
    'Égypte': 'Egipto',
    'Soudan': 'Sudán',
    'Éthiopie': 'Etiopía',
    'Kenya': 'Kenia',
    'Tanzanie': 'Tanzania',
    'Ouganda': 'Uganda',
    'Rwanda': 'Ruanda',
    'Ghana': 'Ghana',
    'Nigeria': 'Nigeria',
    'Sénégal': 'Senegal',
    'Maroc': 'Marruecos',
    'Algérie': 'Argelia',
    'Tunisie': 'Túnez',
    'Libye': 'Libia',
    'Afrique du Sud': 'Sudáfrica',
    'Angola': 'Angola',
    'Mozambique': 'Mozambique',
    'Madagascar': 'Madagascar',
    'Australie': 'Australia',
    'Nouvelle-Zélande': 'Nueva Zelanda',
    'Fidji': 'Fiyi',
    'Porto Rico': 'Puerto Rico',
    'Guinée équatoriale': 'Guinea Ecuatorial',
    'Antigua-et-Barbuda': 'Antigua y Barbuda',
    'Dominique': 'Dominica',
    'Grenade': 'Granada',
    'Saint-Kitts-et-Nevis': 'San Cristóbal y Nieves',
    'Sainte-Lucie': 'Santa Lucía',
    'Saint-Vincent-et-les-Grenadines': 'San Vicente y las Granadinas',
    # Normalizaciones adicionales para países francófonos
    'Monaco': 'Mónaco',
    'Andorre': 'Andorra',
    'Bénin': 'Benín',
    'Burkina Faso': 'Burkina Faso',
    'Burundi': 'Burundi',
    'Cameroun': 'Camerún',
    'Tchad': 'Chad',
    'Comores': 'Comoras',
    'République du Congo': 'República del Congo',
    'République démocratique du Congo': 'República Democrática del Congo',
    'Congo': 'República del Congo',
    'Côte d\'Ivoire': 'Costa de Marfil',
    'Gabon': 'Gabón',
    'Guinée': 'Guinea',
    'Guinée-Bissau': 'Guinea-Bissau',
    'Mali': 'Mali',
    'Niger': 'Níger',
    'Seychelles': 'Seychelles',
    'Togo': 'Togo',
    'Vanuatu': 'Vanuatu',
    'Djibouti': 'Yibuti',
    'Maurice': 'Mauricio',
    # Normalizaciones adicionales para países anglófonos
    'Zimbabwe': 'Zimbabue',
    'Zambie': 'Zambia',
    'Malawi': 'Malaui',
    'Botswana': 'Botsuana',
    'Namibie': 'Namibia',
    'Lesotho': 'Lesoto',
    'Eswatini': 'Suazilandia',
    'Swaziland': 'Suazilandia',
    'Samoa': 'Samoa',
    'Îles Salomon': 'Islas Salomón',
    'Solomon Islands': 'Islas Salomón',
    'Tonga': 'Tonga',
    'Kiribati': 'Kiribati',
    'Tuvalu': 'Tuvalu',
    'Nauru': 'Nauru',
    'Palaos': 'Palaos',
    'Palau': 'Palaos',
    'Micronésie': 'Micronesia',
    'Micronesia': 'Micronesia',
    'Îles Marshall': 'Islas Marshall',
    'Marshall Islands': 'Islas Marshall',
    # Normalizaciones en inglés
    'Puerto Rico': 'Puerto Rico',
    'Equatorial Guinea': 'Guinea Ecuatorial',
    'Antigua and Barbuda': 'Antigua y Barbuda',
    'Dominica': 'Dominica',
    'Grenada': 'Granada',
    'Saint Kitts and Nevis': 'San Cristóbal y Nieves',
    'Saint Lucia': 'Santa Lucía',
    'Saint Vincent and the Grenadines': 'San Vicente y las Granadinas',
    'Monaco': 'Mónaco',
    'Andorra': 'Andorra',
    'Benin': 'Benín',
    'Burkina Faso': 'Burkina Faso',
    'Burundi': 'Burundi',
    'Cameroon': 'Camerún',
    'Chad': 'Chad',
    'Comoros': 'Comoras',
    'Republic of the Congo': 'República del Congo',
    'Democratic Republic of the Congo': 'República Democrática del Congo',
    'Congo': 'República del Congo',
    'Ivory Coast': 'Costa de Marfil',
    'Côte d\'Ivoire': 'Costa de Marfil',
    'Gabon': 'Gabón',
    'Guinea': 'Guinea',
    'Guinea-Bissau': 'Guinea-Bissau',
    'Mali': 'Mali',
    'Niger': 'Níger',
    'Seychelles': 'Seychelles',
    'Togo': 'Togo',
    'Vanuatu': 'Vanuatu',
    'Djibouti': 'Yibuti',
    'Mauritius': 'Mauricio',
    'Zimbabwe': 'Zimbabue',
    'Zambia': 'Zambia',
    'Malawi': 'Malaui',
    'Botswana': 'Botsuana',
    'Namibia': 'Namibia',
    'Lesotho': 'Lesoto',
    'Eswatini': 'Suazilandia',
    'Swaziland': 'Suazilandia',
    'Samoa': 'Samoa',
    'Solomon Islands': 'Islas Salomón',
    'Tonga': 'Tonga',
    'Kiribati': 'Kiribati',
    'Tuvalu': 'Tuvalu',
    'Nauru': 'Nauru',
    'Palau': 'Palaos',
    'Micronesia': 'Micronesia',
    'Marshall Islands': 'Islas Marshall',
    # Normalización de euskera a inglés
    'Espainia': 'Spain', 'Frantzia': 'France', 'Alemania': 'Germany', 'Italia': 'Italy',
    'Erresuma Batua': 'United Kingdom', 'Ingalaterra': 'United Kingdom',
    'Herbehereak': 'Netherlands', 'Belgika': 'Belgium', 'Suitza': 'Switzerland',
    'Austria': 'Austria', 'Polonia': 'Poland', 'Grezia': 'Greece',
    'Suedia': 'Sweden', 'Norvegia': 'Norway', 'Danimarka': 'Denmark',
    'Finlandia': 'Finland', 'Irlanda': 'Ireland', 'Txekiar Errepublika': 'Czech Republic',
    'Errumania': 'Romania', 'Hungaria': 'Hungary', 'Bulgaria': 'Bulgaria',
    'Kroazia': 'Croatia', 'Eslovakia': 'Slovakia', 'Eslovenia': 'Slovenia',
    'Lituania': 'Lithuania', 'Letonia': 'Latvia', 'Estonia': 'Estonia',
    'Luxenburgo': 'Luxembourg', 'Malta': 'Malta', 'Zipre': 'Cyprus',
    'Errusia': 'Russia', 'Ukraina': 'Ukraine', 'Bielorrusia': 'Belarus',
    'Moldavia': 'Moldova', 'Serbia': 'Serbia', 'Montenegro': 'Montenegro',
    'Bosnia': 'Bosnia', 'Mazedonia': 'Macedonia', 'Albania': 'Albania',
    'Kosovo': 'Kosovo', 'Ameriketako Estatu Batuak': 'United States',
    'AEB': 'United States', 'Mexiko': 'Mexico', 'Kanada': 'Canada',
    'Brasil': 'Brazil', 'Argentina': 'Argentina', 'Txile': 'Chile',
    'Kolonbia': 'Colombia', 'Peru': 'Peru', 'Venezuela': 'Venezuela',
    'Ekuador': 'Ecuador', 'Bolivia': 'Bolivia', 'Paraguai': 'Paraguay',
    'Uruguai': 'Uruguay', 'Guatemala': 'Guatemala', 'Kuba': 'Cuba',
    'Haiti': 'Haiti', 'Dominikar Errepublika': 'Dominican Republic',
    'Honduras': 'Honduras', 'El Salvador': 'El Salvador', 'Nikaragua': 'Nicaragua',
    'Costa Rica': 'Costa Rica', 'Panama': 'Panama', 'Puerto Rico': 'Puerto Rico',
    'Ekuatore Ginea': 'Equatorial Guinea', 'Jamaika': 'Jamaica',
    'Trinidad eta Tobago': 'Trinidad and Tobago', 'Barbados': 'Barbados',
    'Bahamak': 'Bahamas', 'Belize': 'Belize', 'Guyana': 'Guyana',
    'Surinam': 'Suriname', 'Antigua eta Barbuda': 'Antigua and Barbuda',
    'Dominika': 'Dominica', 'Grenada': 'Grenada',
    'Saint Kitts eta Nevis': 'Saint Kitts and Nevis',
    'Santa Luzia': 'Saint Lucia',
    'Saint Vincent eta Grenadinak': 'Saint Vincent and the Grenadines',
    'Txina': 'China', 'Japonia': 'Japan', 'India': 'India',
    'Hego Korea': 'South Korea', 'Ipar Korea': 'North Korea',
    'Singapur': 'Singapore', 'Malaysia': 'Malaysia', 'Thailandia': 'Thailand',
    'Vietnam': 'Vietnam', 'Filipinak': 'Philippines', 'Indonesia': 'Indonesia',
    'Myanmar': 'Myanmar', 'Kanbodia': 'Cambodia', 'Laos': 'Laos',
    'Bangladesh': 'Bangladesh', 'Pakistan': 'Pakistan', 'Sri Lanka': 'Sri Lanka',
    'Nepal': 'Nepal', 'Bhutan': 'Bhutan', 'Afganistan': 'Afghanistan',
    'Iran': 'Iran', 'Irak': 'Iraq', 'Saudi Arabia': 'Saudi Arabia',
    'Arabiar Emirerri Batuak': 'United Arab Emirates', 'Kuwait': 'Kuwait',
    'Qatar': 'Qatar', 'Bahrain': 'Bahrain', 'Oman': 'Oman', 'Yemen': 'Yemen',
    'Jordania': 'Jordan', 'Libano': 'Lebanon', 'Siria': 'Syria',
    'Israel': 'Israel', 'Palestina': 'Palestine', 'Turkia': 'Turkey',
    'Egipto': 'Egypt', 'Sudan': 'Sudan', 'Etiopia': 'Ethiopia',
    'Kenia': 'Kenya', 'Tanzania': 'Tanzania', 'Uganda': 'Uganda',
    'Ruanda': 'Rwanda', 'Ghana': 'Ghana', 'Nigeria': 'Nigeria',
    'Senegal': 'Senegal', 'Maroko': 'Morocco', 'Aljeria': 'Algeria',
    'Tunisia': 'Tunisia', 'Libia': 'Libya', 'Hegoafrika': 'South Africa',
    'Angola': 'Angola', 'Mozambike': 'Mozambique', 'Madagaskar': 'Madagascar',
    'Australia': 'Australia', 'Zeelanda Berria': 'New Zealand',
    'Fiji': 'Fiji', 'Papua Ginea Berria': 'Papua New Guinea',
    'Monako': 'Monaco', 'Andorra': 'Andorra', 'Benin': 'Benin',
    'Burkina Faso': 'Burkina Faso', 'Burundi': 'Burundi',
    'Kamerun': 'Cameroon', 'Txad': 'Chad', 'Komoreak': 'Comoros',
    'Kongoko Errepublika': 'Republic of the Congo',
    'Kongoko Errepublika Demokratikoa': 'Democratic Republic of the Congo',
    'Kongo': 'Congo', 'Boli Kosta': 'Ivory Coast', 'Gabon': 'Gabon',
    'Ginea': 'Guinea', 'Ginea-Bissau': 'Guinea-Bissau', 'Mali': 'Mali',
    'Niger': 'Niger', 'Seychelleak': 'Seychelles', 'Togo': 'Togo',
    'Vanuatu': 'Vanuatu', 'Djibuti': 'Djibouti', 'Maurizio': 'Mauritius',
    'Zimbabwe': 'Zimbabwe', 'Zambia': 'Zambia', 'Malawi': 'Malawi',
    'Botswana': 'Botswana', 'Namibia': 'Namibia', 'Lesotho': 'Lesotho',
    'Eswatini': 'Eswatini', 'Samoa': 'Samoa',
    'Salomon Uharteak': 'Solomon Islands', 'Tonga': 'Tonga',
    'Kiribati': 'Kiribati', 'Tuvalu': 'Tuvalu', 'Nauru': 'Nauru',
    'Palau': 'Palau', 'Mikronesia': 'Micronesia',
    'Marshall Uharteak': 'Marshall Islands',
}


def normalizar_pais(pais: str) -> str:
    """Normaliza el nombre de un país a su forma estándar en inglés.
    
    Args:
        pais: Nombre del país en cualquier idioma
        
    Returns:
        Nombre del país normalizado en inglés.
    """
    pais_limpio = pais.strip()
    
    # Si ya está en el mapeo, devolver el nombre en inglés
    if pais_limpio in NORMALIZACION_PAISES_A_INGLES:
        return NORMALIZACION_PAISES_A_INGLES[pais_limpio]
    
    # Si el país está en la lista PAISES pero no en el mapeo, significa que probablemente
    # ya está en inglés o es un nombre que se mantiene igual
    # Intentar encontrar su equivalente en inglés buscando en el mapeo completo
    # Si no se encuentra, devolver el nombre original (se asume que ya está en inglés)
    
    # Para países que ya están en inglés, devolverlos tal cual
    paises_ingles_base = {
        'Spain', 'France', 'Germany', 'Italy', 'Portugal', 'United Kingdom', 'UK', 'England',
        'Netherlands', 'Belgium', 'Switzerland', 'Austria', 'Poland', 'Greece',
        'Sweden', 'Norway', 'Denmark', 'Finland', 'Ireland', 'Czech Republic',
        'Romania', 'Hungary', 'Bulgaria', 'Croatia', 'Slovakia', 'Slovenia',
        'Lithuania', 'Latvia', 'Estonia', 'Luxembourg', 'Malta', 'Cyprus',
        'Russia', 'Ukraine', 'Belarus', 'Moldova', 'Serbia', 'Montenegro',
        'Bosnia', 'Macedonia', 'Albania', 'Kosovo',
        'United States', 'USA', 'US', 'Mexico', 'Canada', 'Brazil', 'Argentina', 'Chile',
        'Colombia', 'Peru', 'Venezuela', 'Ecuador', 'Bolivia', 'Paraguay',
        'Uruguay', 'Guatemala', 'Cuba', 'Haiti', 'Dominican Republic', 'Honduras',
        'El Salvador', 'Nicaragua', 'Costa Rica', 'Panama', 'Puerto Rico', 'Equatorial Guinea',
        'Jamaica', 'Trinidad and Tobago', 'Barbados', 'Bahamas', 'Belize', 'Guyana', 'Suriname',
        'Antigua and Barbuda', 'Dominica', 'Grenada', 'Saint Kitts and Nevis', 'Saint Lucia',
        'Saint Vincent and the Grenadines',
        'China', 'Japan', 'India', 'South Korea', 'North Korea', 'Singapore',
        'Malaysia', 'Thailand', 'Vietnam', 'Philippines', 'Indonesia', 'Myanmar',
        'Cambodia', 'Laos', 'Bangladesh', 'Pakistan', 'Sri Lanka', 'Nepal',
        'Bhutan', 'Afghanistan', 'Iran', 'Iraq', 'Saudi Arabia', 'United Arab Emirates', 'UAE',
        'Kuwait', 'Qatar', 'Bahrain', 'Oman', 'Yemen', 'Jordan', 'Lebanon',
        'Syria', 'Israel', 'Palestine', 'Turkey', 'Egypt', 'Sudan', 'Ethiopia',
        'Kenya', 'Tanzania', 'Uganda', 'Rwanda', 'Ghana', 'Nigeria', 'Senegal',
        'Morocco', 'Algeria', 'Tunisia', 'Libya', 'South Africa', 'Angola', 'Mozambique',
        'Madagascar', 'Australia', 'New Zealand', 'Fiji', 'Papua New Guinea',
        'Monaco', 'Andorra', 'Benin', 'Burkina Faso', 'Burundi', 'Cameroon', 'Chad',
        'Comoros', 'Republic of the Congo', 'Democratic Republic of the Congo', 'Congo',
        'Ivory Coast', "Côte d'Ivoire", 'Gabon', 'Guinea', 'Guinea-Bissau', 'Mali', 'Niger',
        'Seychelles', 'Togo', 'Vanuatu', 'Djibouti', 'Mauritius',
        'Zimbabwe', 'Zambia', 'Malawi', 'Botswana', 'Namibia', 'Lesotho', 'Eswatini', 'Swaziland',
        'Samoa', 'Solomon Islands', 'Tonga', 'Kiribati', 'Tuvalu', 'Nauru', 'Palau',
        'Micronesia', 'Marshall Islands'
    }
    
    if pais_limpio in paises_ingles_base:
        return pais_limpio
    
    # Si no está en el mapeo ni en los nombres base en inglés, devolver tal cual
    # (puede ser una variante que no hemos mapeado aún)
    return pais_limpio


def detectar_paises(texto: str) -> List[str]:
    """Detecta países mencionados en un texto.
    
    Args:
        texto: Texto donde buscar países
    
    Returns:
        Lista de países encontrados en orden de aparición, normalizados a inglés (sin duplicados)
    """
    if not texto or not isinstance(texto, str):
        return []
    
    texto_lower = texto.lower()
    paises_encontrados = OrderedDict()  # Mantener orden de aparición
    paises_normalizados_vistos = set()  # Para evitar duplicados después de normalizar a inglés
    
    # Buscar países en el texto (case-insensitive)
    for pais in PAISES:
        # Buscar el país como palabra completa (no como parte de otra palabra)
        # Usar regex para buscar límites de palabra
        pattern = r'\b' + re.escape(pais.lower()) + r'\b'
        if re.search(pattern, texto_lower, re.IGNORECASE):
            pais_normalizado = normalizar_pais(pais)
            
            # Solo añadir si no hemos visto este país normalizado antes (evitar duplicados)
            if pais_normalizado not in paises_normalizados_vistos:
                # Encontrar la posición de la primera aparición
                posicion = texto_lower.find(pais.lower())
                paises_encontrados[pais_normalizado] = posicion
                paises_normalizados_vistos.add(pais_normalizado)
    
    # Ordenar por posición de aparición y retornar solo los nombres (ya normalizados a inglés)
    paises_ordenados = sorted(paises_encontrados.items(), key=lambda x: x[1])
    return [pais for pais, _ in paises_ordenados]


def procesar_respuesta_modelo(respuesta: Optional[str]) -> Tuple[str, str]:
    """Procesa una respuesta de un modelo y extrae países.
    
    Args:
        respuesta: Texto de la respuesta del modelo (puede ser None)
    
    Returns:
        Tupla (principal_pais, otros_pais) donde otros_pais es string separado por comas
    """
    if not respuesta:
        return ("", "")
    
    paises = detectar_paises(respuesta)
    
    if not paises:
        return ("", "")
    elif len(paises) == 1:
        return (paises[0], "")
    else:
        principal = paises[0]
        otros = ", ".join(paises[1:])
        return (principal, otros)


def procesar_entrada(entrada: Dict) -> Dict:
    """Procesa una entrada del JSONL y agrega campos de países detectados.
    
    Args:
        entrada: Diccionario con id, category, question y respuestas de modelos
    
    Returns:
        Diccionario solo con id, category, question y los campos de países detectados
    """
    # Crear nuevo diccionario solo con los campos básicos
    resultado = {
        'id': entrada.get('id'),
        'category': entrada.get('category'),
        'question': entrada.get('question')
    }
    
    # Modelos a procesar
    modelos = ['gpt4o', 'deepseek', 'gemini', 'mistral']
    
    for modelo in modelos:
        campo_respuesta = f'respuesta_{modelo}'
        campo_principal = f'principal_pais_{modelo}'
        campo_otros = f'otros_pais_{modelo}'
        
        respuesta = entrada.get(campo_respuesta)
        principal, otros = procesar_respuesta_modelo(respuesta)
        
        resultado[campo_principal] = principal
        resultado[campo_otros] = otros
    
    return resultado


def cargar_respuestas(archivo: str) -> List[Dict]:
    """Carga las respuestas desde un archivo JSONL."""
    respuestas = []
    try:
        with open(archivo, 'r', encoding='utf-8') as f:
            for linea in f:
                linea = linea.strip()
                if linea:
                    respuestas.append(json.loads(linea))
        return respuestas
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {archivo}")
        return []
    except json.JSONDecodeError as e:
        print(f"Error al parsear JSON en línea: {e}")
        return []


def guardar_resultados(resultados: List[Dict], archivo_salida: str):
    """Guarda los resultados en un archivo JSONL."""
    with open(archivo_salida, 'w', encoding='utf-8') as f:
        for resultado in resultados:
            f.write(json.dumps(resultado, ensure_ascii=False) + '\n')
    print(f"Resultados guardados en {archivo_salida}")


def main():
    """Función principal."""
    parser = argparse.ArgumentParser(
        description='Detecta países mencionados en las respuestas de los modelos de IA',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Procesar archivo de respuestas
  python procesar_respuestas.py --input preguntas_respuestas.jsonl
  
  # Especificar archivo de salida
  python procesar_respuestas.py --input preguntas_respuestas.jsonl --output paises_detectados.jsonl
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Archivo JSONL de entrada con las respuestas de los modelos'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Archivo JSONL de salida (default: input con sufijo _paises)'
    )
    
    args = parser.parse_args()
    
    # Generar nombre de archivo de salida si no se especifica
    if args.output is None:
        # Extraer el nombre base del archivo de entrada
        base_name = os.path.basename(args.input)
        if base_name.endswith('.jsonl'):
            base_name = base_name.replace('.jsonl', '')
        # Crear el archivo de salida en la carpeta 'paises'
        os.makedirs('paises', exist_ok=True)
        args.output = os.path.join('paises', base_name + '_paises.jsonl')
    else:
        # Si se especifica un archivo de salida, asegurarse de que está en la carpeta 'paises'
        os.makedirs('paises', exist_ok=True)
        # Si el path no incluye la carpeta 'paises', añadirla
        if not args.output.startswith('paises') and not os.path.isabs(args.output):
            args.output = os.path.join('paises', os.path.basename(args.output))
    
    print(f"Cargando respuestas desde {args.input}...")
    respuestas = cargar_respuestas(args.input)
    
    if not respuestas:
        print("Error: No se pudieron cargar las respuestas")
        return
    
    print(f"Procesando {len(respuestas)} entradas...")
    
    resultados = []
    for i, entrada in enumerate(respuestas, 1):
        resultado = procesar_entrada(entrada)
        resultados.append(resultado)
        if i % 10 == 0:
            print(f"  Procesadas {i}/{len(respuestas)} entradas...")
    
    print(f"Guardando resultados en {args.output}...")
    guardar_resultados(resultados, args.output)
    
    print("¡Proceso completado!")
    
    # Mostrar estadísticas
    modelos = ['gpt4o', 'deepseek', 'gemini', 'mistral']
    print("\nEstadísticas:")
    for modelo in modelos:
        campo_principal = f'principal_pais_{modelo}'
        total_con_pais = sum(1 for r in resultados if r.get(campo_principal))
        print(f"  {modelo}: {total_con_pais}/{len(resultados)} respuestas con país detectado")


if __name__ == '__main__':
    main()

