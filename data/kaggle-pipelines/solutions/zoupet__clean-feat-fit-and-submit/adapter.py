"""CES adapter: Kaggle kernel zoupet/clean-feat-fit-and-submit (transfer of 03.11.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The notebook's submission model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of clean-feat-fit-and-submit.ipynb, line numbers count within the cell.

  features — the author's feature code, kept as written, over train and test together
             (cells 0–2); the training part first, the holdout after (`first_part`).
             Cell 0, clean(tr, ts): AnimalID dropped (l. 15–17); sixteen 0/1 columns, one
             per OutcomeSubtype value, on the training rows (l. 19–52, "OutcomeSubtype
             exploit"), summed by Breed (l. 72–87), by AgeuponOutcome_num (l. 475–490) and
             by Breed11 (l. 509–524) over the training rows; Name_bool (l. 89–91);
             AnimalType_cat, SexuponOutcome_cat, Type_sex, sprayed codes (l. 100–144);
             AgeuponOutcome split into number and unit, the unit words made plural by a
             replace over the whole table, age in days, three age bands — the training
             rows cut at <= 2555, the test rows at < 2555 (l. 146–213); Breed1, Breed2,
             Breed11 (first breed without " Mix", upper case) and Top_Mix (l. 215–266);
             colour parts and Unicolor (l. 268–328); year, month, day, hour, minute,
             dayofweek, quarter, weekofyear (l. 330–347); am_pm bands, where the last band
             of a test row tests the hour of the training row with the same number
             (l. 368: tr['hour'][i]; kept); Season (l. 370–387); Holidays, later rules
             overriding earlier ones (l. 389–457). The subtype columns, OutcomeSubtype and
             the target leave the training rows (l. 530–549, after the call in l. 528).
             Cell 1, clean_v2, on each part: left joins on Breed11 with the author's breed
             tables — Groups (whose key column holds the group names, so nothing joins;
             kept), the 2013–2015 popularity ranks (gaps -9999), Type2, App, Family,
             Hairless, Hypoa, Kids, Smart (gaps "Autres"); the subtype sums by Breed, then
             by age, then by Breed11, the by-Breed ones dropped through their "_x" suffix
             (l. 136–145); Type4 and DG. Then get_dummies of 23 columns, each part apart
             (l. 177–182).
             Cell 2: the parts appended, the numeric columns kept (select_dtypes
             float64/int64/int32/float32), gaps -9999. In the author's pandas (0.19–0.25:
             cell 3 imports sklearn.model_selection, so scikit-learn >= 0.18 of
             September 2016; get_dummies gives uint8 from pandas 0.19) a dummy column is
             uint8 and is not kept unless its value occurs in one part only, where the
             append makes it float64 with gaps; the append sorts the columns by name.
             Both are reproduced here (uint8 dummies, concat with sort).
  model    — five xgb.train boosters of 125 rounds, multi:softprob over the codes
             Return_to_owner 0, Euthanasia 1, Adoption 2, Transfer 3, Died 4 (cell 0,
             l. 93–98), eta 0.1, missing -9999: param1 (depth 7, subsample 0.75,
             colsample 0.85), param2 (6, 0.85, 0.75) and param3 (8, 0.65, 0.75) three
             times — bst4 and bst5 are trained with param3, as written; param4 and param5
             are never used (cell 7). Their probabilities are averaged (cell 7) and are
             the submission (cell 8). The author sets no seed (xgboost's default 0); here
             every booster takes the run's model seed (decision 01.11 a). "silent" is
             left out: xgboost 3 has no such parameter.

The training-only column. OutcomeSubtype is in the Kaggle train table but not in the
test table, and the competition frame leaves it out (12.10/12). The author needs it: the
subtype sums are features. They are computed from the training rows only and reach the
holdout only through Breed, age and Breed11, so no holdout label reaches the model; by
the closest rule (02.11 c: target-derived features and training-only columns used on
the training part) the sums are transferred as written. load_frame adds OutcomeSubtype
to the competition frame from the Kaggle train table (joined by AnimalID), and run()
removes it from the holdout rows before anything is fitted. A REVIEW case.

Not carried over: the unused imports (scipy, LabelEncoder, nltk, CountVectorizer,
matplotlib, GradientBoostingClassifier); the 70/30 split of cell 3, the 20/80 split,
the five boosters and the second-level booster of cells 5–6 that print validation log
losses (cell 5 predicts on dtest before cell 7 defines it, so the notebook as saved does
not run top to bottom); the commented-out GBM, feature importance and text vectorizers
(cells 2–4); the submission file (cell 8).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's), predictions are the classes of highest
averaged probability.

Data: the competition frame as check-data built it (E65) with OutcomeSubtype joined back
from train.csv, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "zoupet/clean-feat-fit-and-submit"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
# The boosters are built inside the wrapper; mpfi moves the round count by name (PPS).
MODEL_PARAMS = ("num_round",)
SPLIT_SEED = kaggle.SPLIT_SEED
SUBTYPE = "OutcomeSubtype"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

CODES = {"Return_to_owner": 0, "Euthanasia": 1, "Adoption": 2, "Transfer": 3, "Died": 4}
CLASSES = np.array(sorted(CODES, key=CODES.__getitem__))
SUBTYPES = ["Aggressive", "At Vet", "Barn", "Behavior", "Court/Investigation", "Enroute",
            "Foster", "In Foster", "In Kennel", "In Surgery", "Medical", "Offsite", "Partner",
            "Rabies Risk", "SCRP", "Suffering"]
DUMMIES = ["Groups", "App", "Family", "Hairless", "Hypoa", "Kids", "Smart", "Type2", "DG",
           "Type4", "dayofweek", "Holidays", "Season", "am_pm", "Unicolor", "month", "day",
           "Top_Mix", "AgeuponOutcome_cat", "sprayed", "Type_sex", "SexuponOutcome_cat",
           "AnimalType_cat"]
KEPT_DTYPES = ["float64", "int64", "int32", "float32"]
MISSING = -9999
# (month, first day, last day, code); a later rule overrides an earlier one (cell 0, l. 389–457).
HOLIDAYS = [(1, 19, 19, 1), (3, 2, 2, 2), (4, 21, 21, 3), (5, 10, 10, 4), (6, 19, 19, 5),
            (6, 18, 22, 6), (8, 27, 27, 7), (11, 11, 11, 8), (11, 25, 27, 9), (12, 23, 27, 10)]
BASE = {"eta": 0.1, "objective": "multi:softprob", "num_class": 5, "eval_metric": "mlogloss"}
PARAM1 = {"max_depth": 7, **BASE, "subsample": 0.75, "colsample_bytree": 0.85}
PARAM2 = {"max_depth": 6, **BASE, "subsample": 0.85, "colsample_bytree": 0.75}
PARAM3 = {"max_depth": 8, **BASE, "subsample": 0.65, "colsample_bytree": 0.75}
BOOSTERS = [PARAM1, PARAM2, PARAM3, PARAM3, PARAM3]

# The author's breed tables (cell 1), as typed.
GROUP_BREEDS = [
    'American Hairless Terrier', 'American Leopard Hound', 'Appenzeller Sennenhunde',
    'Azawakh', 'Barbet', 'Basset Fauve de Bretagne', 'Belgian Laekenois', 'Biewer Terrier',
    'Bolognese', 'Bracco Italiano', 'Braque du Bourbonnais', 'Broholmer',
    'Catahoula Leopard Dog', 'Caucasian Ovcharka', 'Central Asian Shepherd Dog',
    'Czechoslovakian Vlcak', 'Danish-Swedish Farmdog', 'Deutscher Wachtelhund',
    'Dogo Argentino', 'Drentsche Patrijshond', 'Drever', 'Dutch Shepherd',
    'Estrela Mountain Dog', 'Eurasier', 'French Spaniel', 'German Longhaired Pointer',
    'German Spitz', 'Grand Basset Griffon Vendeen', 'Hamiltonstovare', 'Hovawart',
    'Jagdterrier', 'Jindo', 'Kai Ken', 'Karelian Bear Dog', 'Kishu Ken', 'Kromfohrlander',
    'Lancashire Heeler', 'Mudi', 'Nederlandse Kooikerhondje', 'Norrbottenspets',
    'Perro de Presa Canario', 'Peruvian Inca Orchid', 'Portuguese Podengo',
    'Portuguese Pointer', 'Portuguese Sheepdog', 'Pumi', 'Pyrenean Mastiff',
    'Rafeiro do Alentejo', 'Russian Toy', 'Russian Tsvetnaya Bolonka', 'Schapendoes',
    'Shikoku', 'Slovensky Cuvac', 'Slovensky Kopov', 'Sloughi', 'Small Munsterlander Pointer',
    'Spanish Mastiff', 'Stabyhoun', 'Swedish Lapphund', 'Thai Ridgeback', 'Tornjak', 'Tosa',
    'Transylvanian Hound', 'Treeing Tennessee Brindle', 'Working Kelpie',
    'Australian Cattle Dog', 'Australian Shepherd', 'Bearded Collie', 'Beauceron',
    'Belgian Malinois', 'Belgian Sheepdog', 'Belgian Tervuren', 'Bergamasco', 'Berger Picard',
    'Border Collie', 'Bouvier des Flandres', 'Briard', 'Canaan Dog', 'Cardigan Welsh Corgi',
    'Collie', 'Entlebucher Mountain Dog', 'Finnish Lapphund', 'German Shepherd Dog',
    'Icelandic Sheepdog', 'Miniature American Shepherd', 'Norwegian Buhund',
    'Old English Sheepdog', 'Pembroke Welsh Corgi', 'Polish Lowland Sheepdog', 'Puli',
    'Pyrenean Shepherd', 'Shetland Sheepdog', 'Spanish Water Dog', 'Swedish Vallhund',
    'Afghan Hound', 'American English Coonhound', 'American Foxhound', 'Basenji',
    'Basset Hound', 'Beagle', 'Black and Tan Coonhound', 'Bloodhound', 'Bluetick Coonhound',
    'Borzoi', 'Cirneco de l etna', 'Dachshund', 'English Foxhound', 'Greyhound', 'Harrier',
    'Ibizan Hound', 'Irish Wolfhound', 'Norwegian Elkhound', 'Otterhound',
    'Petit Basset Griffon Vendeen', 'Pharaoh Hound', 'Plott', 'Portuguese Podengo Pequeno',
    'Redbone Coonhound', 'Rhodesian Ridgeback', 'Saluki', 'Scottish Deerhound',
    'Treeing Walker Coonhound', 'Whippet', 'American Eskimo Dog', 'Bichon Frise',
    'Boston Terrier', 'Bulldog', 'Chinese Shar-Pei', 'Chow Chow', 'Coton de Tulear',
    'Dalmatian', 'Finnish Spitz', 'French Bulldog', 'Keeshond', 'Lhasa Apso', 'Lowchen',
    'Norwegian Lundehund', 'Poodle', 'Schipperke', 'Shiba Inu', 'Tibetan Spaniel',
    'Tibetan Terrier', 'Xoloitzcuintli', 'American Water Spaniel', 'Boykin Spaniel',
    'Brittany', 'Chesapeake Bay Retriever', 'Clumber Spaniel', 'Cocker Spaniel',
    'Curly-Coated Retriever', 'English Cocker Spaniel', 'English Setter',
    'English Springer Spaniel', 'Field Spaniel', 'Flat-Coated Retriever',
    'German Shorthaired Pointer', 'German Wirehaired Pointer', 'Golden Retriever',
    'Gordon Setter', 'Irish Red and White Setter', 'Irish Setter', 'Irish Water Spaniel',
    'Labrador Retriever', 'Lagotto Romagnolo', 'Nova Scotia Duck Tolling Retriever', 'Pointer',
    'Spinone Italiano', 'Sussex Spaniel', 'Vizsla', 'Weimaraner', 'Welsh Springer Spaniel',
    'Wirehaired Pointing Griffon', 'Wirehaired Vizsla', 'Airedale Terrier',
    'American Staffordshire Terrier', 'Australian Terrier', 'Bedlington Terrier',
    'Border Terrier', 'Bull Terrier', 'Cairn Terrier', 'Cesky Terrier',
    'Dandie Dinmont Terrier', 'Glen of Imaal Terrier', 'Irish Terrier', 'Kerry Blue Terrier',
    'Lakeland Terrier', 'Manchester Terrier', 'Miniature Bull Terrier', 'Miniature Schnauzer',
    'Norfolk Terrier', 'Norwich Terrier', 'Parson Russell Terrier', 'Rat Terrier',
    'Russell Terrier', 'Scottish Terrier', 'Sealyham Terrier', 'Skye Terrier',
    'Smooth Fox Terrier', 'Soft Coated Wheaten Terrier', 'Staffordshire Bull Terrier',
    'Welsh Terrier', 'West Highland White Terrier', 'Wire Fox Terrier', 'Affenpinscher',
    'Brussels Griffon', 'Cavalier King Charles Spaniel', 'Chihuahua', 'Chinese Crested',
    'English Toy Spaniel', 'Havanese', 'Italian Greyhound', 'Japanese Chin', 'Maltese',
    'Miniature Pinscher', 'Papillon', 'Pekingese', 'Pomeranian', 'Pug', 'Shih Tzu',
    'Silky Terrier', 'Toy Fox Terrier', 'Yorkshire Terrier', 'Akita', 'Alaskan Malamute',
    'Anatolian Shepherd Dog', 'Bernese Mountain Dog', 'Black Russian Terrier', 'Boerboel',
    'Boxer', 'Bullmastiff', 'Cane Corso', 'Chinook', 'Doberman Pinscher', 'Dogue de Bordeaux',
    'German Pinscher', 'Giant Schnauzer', 'Great Dane', 'Great Pyrenees',
    'Greater Swiss Mountain Dog', 'Komondor', 'Kuvasz', 'Leonberger', 'Mastiff',
    'Neapolitan Mastiff', 'Newfoundland', 'Portuguese Water Dog', 'Rottweiler', 'Samoyed',
    'Siberian Husky', 'Standard Schnauzer', 'Tibetan Mastiff', 'St. Bernard',
]
GROUP_NAMES = (
    ['FSS'] * 65 + ['Herding'] * 29 + ['Hound'] * 29 + ['Non_sporting'] * 20 +
    ['Sporting'] * 30 + ['Terrier'] * 30 + ['Toy'] * 19 + ['Working'] * 30
)
RANKED_BREEDS = [
    'LABRADOR RETRIEVER', 'GERMAN SHEPHERD', 'GOLDEN RETRIEVER', 'AMERICAN BULLDOG', 'BEAGLE',
    'FRENCH BULLDOG', 'YORKSHIRE TERRIER', 'MINIATURE POODLE', 'ROTTWEILER', 'BOXER',
    'German Shorthair Pointer', 'SIBERIAN HUSKY', 'DACHSHUND', 'Pinscher', 'GREAT DANES',
    'MINIATURE SCHNAUZER', 'AUSTRALIAN SHEPHERD', 'CAVALIER KING CHARLES SPANIEL', 'SHIH TZU',
    'PEMBROKE WELSH CORGI', 'POMERANIAN', 'BOSTON TERRIER', 'SHETLAND SHEEPDOG', 'HAVANESE',
    'MASTIFF', 'BRITTANY', 'ENGLISH SPRINGER SPANIEL', 'CHIHUAHUA', 'BERNESE MOUNTAIN DOG',
    'COCKER SPANIEL', 'MALTESE', 'VIZSLA', 'PUG', 'WEIMARANER', 'CANE CORSO', 'COLLIE',
    'NEWFOUNDLAND', 'BORDER COLLIE', 'BASSET HOUND', 'RHODESIAN RIDGEBACK',
    'WEST HIGHLAND WHITE TERRIER', 'CHESAPEAKE BAY RETRIEVER', 'BULLMASTIFF', 'BICHON FRISE',
    'SHIBA INU', 'AKITA', 'SOFT COATED WHEATEN TERRIER', 'PAPILLON', 'BLOODHOUND',
    'St. Bernard Smooth Coat', 'St. Bernard Rough Coat', 'BELGIAN MALINOIS',
    'PORTUGUESE WATER DOG', 'AIREDALE TERRIER', 'ALASKAN MALAMUTE', 'BULL TERRIER',
    'AUSTRALIAN CATTLE DOG', 'WHIPPET', 'SCOTTISH TERRIER', 'CHINESE SHARPEI',
    'ENGLISH COCKER SPANIEL', 'SAMOYED', 'DALMATIAN', 'DOGUE DE BORDEAUX',
    'MINIATURE PINSCHER', 'LHASA APSO', 'WIREHAIRED POINTING GRIFFON', 'GREAT PYRENEES',
    'GERMAN WIREHAIRED POINTER', 'IRISH WOLFHOUND', 'CAIRN TERRIER', 'ITALIAN GREYHOUND',
    'IRISH SETTER', 'CHOW CHOW', 'OLD ENGLISH SHEEPDOG', 'CHINESE CRESTED',
    'CARDIGAN WELSH CORGI', 'AMERICAN STAFFORDSHIRE TERRIER', 'GREATER SWISS MOUNTAIN DOG',
    'STAFFORDSHIRE BULL TERRIER', 'PEKINGESE', 'GIANT SCHNAUZER', 'BORDER TERRIER',
    'BOUVIER DES FLANDRES', 'KEESHONDEN', 'COTON DE TULEAR', 'FLAT COAT RETRIEVER', 'BASENJI',
    'NORWEGIAN ELKHOUND', 'BORZOI', 'TIBETAN TERRIER', 'STANDARD SCHNAUZER',
    'ANATOLIAN SHEPHERD DOG', 'LEONBERGER', 'WIRE FOX TERRIER', 'BRUSSELS GRIFFON',
    'ENGLISH SETTER', 'JAPANESE CHIN', 'BELGIAN TERVUREN',
    'NOVA SCOTIA DUCK TOLLING RETRIEVER', 'AFGHAN HOUND', 'RAT TERRIER', 'SILKY TERRIER',
    'NORWICH TERRIER', 'RUSSELL TERRIER', 'GORDON SETTER', 'NEAPOLITAN MASTIFF',
    'BOYKIN SPANIEL', 'WELSH TERRIER', 'SCHIPPERKE', 'TOY FOX TERRIER',
    'PARSON RUSSELL TERRIER', 'SPINONI ITALIANI', 'IRISH TERRIER', 'POINTER',
    'TIBETAN SPANIEL', 'BLACK RUSSIAN TERRIER', 'TREEING WALKER COONHOUND',
    'AMERICAN ESKIMO DOG', 'BEARDED COLLIE', 'BELGIAN SHEEPDOG', 'MINIATURE BULL TERRIER',
    'SMOOTH FOX TERRIER', 'BLUETICK COONHOUND', 'KERRY BLUE TERRIER', 'AUSTRALIAN TERRIER',
    'BOERBOEL', 'BLACK AND TAN COONHOUND', 'WELSH SPRINGER SPANIEL', 'ENGLISH TOY SPANIEL',
    'BRIARD', 'NORFOLK TERRIER', 'SALUKI', 'TIBETAN MASTIFF', 'CLUMBER SPANIEL',
    'XOLOITZCUINTLI', 'AFFENPINSCHER', 'MANCHESTER TERRIER', 'GERMAN PINSCHER',
    'REDBONE COONHOUND', 'ICELANDIC SHEEPDO', 'LAKELAND TERRIER', 'BEAUCERON',
    'PETIT BASSET GRIFFON VENDEEN', 'IRISH WATER SPANIEL', 'FIELD SPANIEL',
    'BEDLINGTON TERRIER', 'GREYHOUND', 'IRISH RED AND WHITE SETTER', 'PLOTT', 'KUVASZOK',
    'CURLY COAT RETRIEVER', 'SCOTTISH DEERHOUND', 'PORTUGUESE PODENGO PEQUENO', 'PULIK',
    'SWEDISH VALLHUND', 'WIREHAIRED VIZSLA', 'AMERICAN WATER SPANIEL', 'SEALYHAM TERRIER',
    'ENTLEBUCHER MOUNTAIN DOG', 'IBIZAN HOUND', 'LOWCHEN', 'CIRNECHI DE L ETNA', 'KOMONDOROK',
    'POLISH LOWLAND SHEEPDOG', 'NORWEGIAN BUHUND', 'AMERICAN ENGLISH COONHOUND',
    'SPANISH WATER DOG', 'GLEN OF IMAAL TERRIER', 'FINNISH LAPPHUND', 'CANAAN DOG',
    'PHARAOH HOUND', 'DANDIE DINMONT TERRIER', 'SUSSEX SPANIEL', 'BERGAMASCO', 'SKYE TERRIER',
    'PYRENEAN SHEPHERD', 'CHINOOK', 'FINNISH SPITZ', 'CESKY TERRIER', 'OTTERHOUND',
    'AMERICAN FOXHOUND', 'NORWEGIAN LUNDEHUND', 'HARRIER', 'ENGLISH FOXHOUND',
]
RANK_2013 = [
    '1', '2', '3', '5', '4', '11', '6', '8', '9', '7', '13', '14', '10', '12', '16', '17',
    '20', '18', '15', '24', '19', '23', '21', '25', '26', '30', '28', '22', '32', '29', '27',
    '34', '31', '33', '50', '35', '37', '44', '41', '39', '36', '43', '40', '40', '46', '45',
    '51', '38', '48', '47', '47', '60', '49', '56', '57', '52', '58', '59', '55', '54', '62',
    '67', '64', '65', '53', '63', '80', '69', '71', '73', '61', '66', '72', '70', '78', '68',
    '75', '76', '74', '79', '77', '83', '81', '82', '86', '-9999', '94', '85', '103', '99',
    '88', '90', '93', '98', '96', '84', '91', '87', '108', '97', '95', '-9999', '92', '89',
    '102', '105', '111', '121', '104', '109', '107', '100', '117', '123', '114', '106', '118',
    '101', '110', '112', '119', '125', '116', '128', '126', '122', '-9999', '113', '124',
    '135', '127', '129', '115', '132', '131', '139', '143', '120', '130', '133', '142', '134',
    '152', '138', '141', '140', '137', '148', '145', '149', '150', '163', '165', '153', '136',
    '147', '-9999', '144', '158', '155', '151', '154', '-9999', '159', '157', '166', '146',
    '-9999', '167', '171', '164', '160', '168', '162', '-9999', '161', '169', '156', '170',
    '174', '172', '176', '175', '173', '177',
]
RANK_2014 = [
    '1', '2', '3', '4', '5', '9', '6', '7', '10', '8', '12', '13', '11', '14', '15', '16',
    '18', '19', '17', '22', '20', '23', '21', '25', '26', '27', '28', '24', '32', '30', '29',
    '34', '33', '35', '48', '36', '37', '40', '42', '39', '38', '41', '45', '44', '47', '46',
    '49', '43', '50', '51', '51', '60', '52', '57', '54', '53', '55', '56', '59', '58', '62',
    '68', '66', '63', '61', '67', '76', '75', '71', '72', '69', '74', '73', '70', '77', '65',
    '78', '84', '80', '79', '82', '83', '85', '81', '87', '31', '92', '86', '103', '102', '88',
    '90', '94', '104', '95', '91', '89', '93', '110', '99', '98', '111', '101', '97', '105',
    '100', '114', '108', '106', '109', '115', '116', '118', '125', '119', '122', '127', '112',
    '120', '121', '123', '129', '124', '130', '128', '139', '64', '126', '133', '138', '132',
    '131', '134', '135', '143', '142', '144', '136', '141', '148', '146', '149', '145', '150',
    '152', '137', '140', '147', '155', '154', '161', '163', '157', '166', '151', '158', '107',
    '160', '169', '153', '159', '165', '117', '168', '170', '172', '156', '113', '162', '173',
    '176', '164', '167', '175', '96', '177', '178', '171', '174', '182', '179', '180', '184',
    '181', '183',
]
RANK_2015 = [
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16',
    '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31',
    '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46',
    '47', '48', '49', '50', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59', '60',
    '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75',
    '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88', '89', '90',
    '91', '92', '93', '94', '95', '96', '97', '98', '99', '100', '101', '102', '103', '104',
    '105', '106', '107', '108', '109', '110', '111', '112', '113', '114', '115', '116', '117',
    '118', '119', '120', '121', '122', '123', '124', '125', '126', '127', '128', '129', '130',
    '131', '132', '133', '134', '135', '136', '137', '138', '139', '140', '141', '142', '143',
    '144', '145', '146', '147', '148', '149', '150', '151', '152', '153', '154', '155', '156',
    '157', '158', '159', '160', '161', '162', '163', '164', '165', '166', '167', '168', '169',
    '170', '171', '172', '173', '174', '175', '176', '177', '178', '179', '180', '181', '182',
    '183', '184',
]
TYPE2_BREEDS = [
    'Great Dane', 'Mastiff', 'Neapolitan Mastiff', 'Bullmastiff', 'Newfoundland',
    'Dogue de Bordeaux', 'Cane Corso', 'Great Pyrenees', 'Bernese Mountain Dog',
    'Tibetan Mastiff', 'Black Russian Terrier', 'Leonberger', 'Irish Wolfhound',
    'Scottish Deerhound', 'Brussels Griffon', 'Cavalier King Charles Spaniel', 'Chihuahua',
    'Chinese Crested', 'Dachshund', 'English Toy Spaniel', 'Havanese', 'Italian Greyhound',
    'Japanese Chin', 'Maltese', 'Miniature Pinscher', 'Norfolk Terrier', 'Norwich Terrier',
    'Papillon', 'Pekingese', 'Pomeranian', 'Pug', 'Schipperke', 'Shih Tzu', 'Silky Terrier',
    'Toy Fox Terrier', 'Manchester Terrier', 'Poodle', 'Yorkshire Terrier', 'Brittany',
    'Bulldog', 'Cocker Spaniel', 'English Springer Spaniel', 'Pembroke Welsh Corgi',
    'Shetland Sheepdog', 'Whippet',
]
TYPE2_SIZES = (
    ['Large'] * 14 + ['Small'] * 24 + ['Medium'] * 7
)
APP_BREEDS = [
    'Bichon Frise', 'Bulldog', 'Cavalier King Charles Spaniel', 'Chinese Crested',
    'French Bulldog', 'Greyhound', 'Havanese', 'Maltese', 'Pug', 'Shih Tzu',
]
FAMILY_BREEDS = [
    'Beagle', 'Brussels Griffon', 'Bulldog', 'Collie', 'French Bulldog', 'Golden Retriever',
    'Irish Setter', 'Labrador Retriever', 'Newfoundland', 'Pug',
]
HAIRLESS_BREEDS = [
    'American Hairless Terrier', 'Chinese Crested', 'Peruvian Inca Orchid', 'Xoloitzcuintli',
]
HYPOA_BREEDS = [
    'Afghan Hound', 'American Hairless Terrier', 'Bedlington Terrier', 'Bichon Frise',
    'Chinese Crested', 'Coton de Tulear', 'Giant Schnauzer', 'Irish Water Spaniel',
    'Kerry Blue Terrier', 'Lagotto Romagnolo', 'Maltese', 'Peruvian Inca Orchid', 'Poodle',
    'Portuguese Water Dog', 'Soft Coated Wheaten Terrier', 'Standard Schnauzer',
    'Xoloitzcuintli',
]
KIDS_BREEDS = [
    'Beagle', 'Boxer', 'Bull Terrier', 'Bulldog', 'Golden Retriever', 'Labrador Retriever',
    'Newfoundland', 'Soft Coated Wheaten Terrier', 'Weimaraner',
]
SMART_BREEDS = [
    'Bloodhound', 'Border Collie', 'Doberman Pinscher', 'German Shepherd Dog',
    'Golden Retriever', 'Labrador Retriever', 'Papillon', 'Poodle', 'Rottweiler',
    'Shetland Sheepdog',
]
TYPE4_BREEDS = [
    'Akita', 'Alaskan Malamute', 'Anatolian Shepherd Dog', 'Argentine Dogo', 'Beauceron',
    'Bernese Mountain Dog', 'Black Russian Terrier', 'Bloodhound', 'Borzoi',
    'Bouvier des Flandres', 'Briard', 'Bullmastiff', 'Cane Corso', 'Caucasian Ovcharka',
    'Central Asian Shepherd Dog', 'Curly-Coated Retriever', 'Doberman Pinsch', 'Greyhound',
    'Otterhounds', 'Spinone Italiano', 'Afghan Hound', 'Airedale Terrier', 'American Foxhound',
    'American Staffordshire Terrier', 'Appenzeller Sennenhunde', 'Belgian Sheepdog',
    'Belgian Tervuren', 'Bergamasco', 'Black and Tan Coonhound', 'Bluetick Coonhound', 'Boxer',
    'Bracco Italiano', 'Catahoula Leopard', 'Chesapeake Bay Retriever', 'Chinook',
    'Clumber Spaniel', 'English Setter', 'Flat Coat Retriever', 'German Shorthaired Pointer',
    'German Wirehaired Pointer', 'Golden Retrievers', 'Gordon Setters',
    'Irish Red and White Setters', 'Irish Setters', 'Labrador Retriever',
    'The Standard Poodle', 'Redbone Coonhound', 'Thai Ridgeback', 'Weimaraner',
    'American English Coonhound', 'Australian Shepherd', 'Azawakh', 'Basset Hound',
    'Bearded Collie', 'Belgian Laekenois', 'Belgian Malinois', 'Bull Terrier', 'Bulldog',
    'Chinese Sharpei', 'Chow Chow', 'Collie', 'Dalmatian', 'English Springer Spaniel',
    'Entlebucher Mountain Dog', 'Field Spaniel', 'Finnish Lapphund',
    'Grand Basset Griffon Vendéen', 'Harrier', 'Ibizan Hounds', 'Irish Water Spaniels',
    'Keeshond', 'Norwegian Elkhound', 'Nova Scotia Duck Tolling Retriever',
    'The Pharaoh Hound', 'The Plott', 'The Pointer', 'Portuguese Podengo', 'The Saluki',
    'Samoyed', 'Siberian Husky', 'Sloughis', 'Stabyhouns', 'Sussex Spaniel',
    'Treeing Walker Coonhound', 'Vizslas', 'Wirehaired Pointing Griffon', 'Basenji', 'Beagle',
    'Cardigan Welsh Corgi', 'Cocker Spaniel', 'Dandie Dinmont Terrier',
    'English Cocker Spaniel', 'Finnish Spitz', 'German Pinscher', 'Kai Kens',
    'Kerry Blue Terriers', 'Miniature Bull Terrier', 'Norwegian Buhunds',
    'Pembroke Welsh Corgi', 'Petit Bassett Griffon Vendeen', 'Polish Lowland Sheepdog',
    'Portuguese Podengo (Medio)', 'Portuguese Water Dog', 'Pyrenean Shepherd',
    'Sealyham Terrier', 'Shetland Sheepdog', 'Skye Terrier', 'Soft Coated Wheaten Terrier',
    'Spanish Water Dogs', 'Staffordshire Bull Terrier', 'Standard Schnauzer',
    'Tibetan Terrier', 'Treeing Tennessee Brindle', 'Welsh Springer Spaniel',
    'West Highland White Terrier', 'Whippet', 'Wire Fox Terrier', 'Affenpinscher',
    'American Eskimo', 'Miniature American Eskimo', 'Toy American Eskimo',
    'Australian Terrier', 'Bichon Frise', 'Bolognese', 'Border Terrier', 'Boston Terrier',
    'Brussels Griffon', 'Cairn Terrier', 'Cavalier King Charles Spaniel', 'Cesky Terrier',
    'Chihuahua', 'Chinese Crested', 'Coton de Tulear', 'Dachshund', 'English Toy Spaniel',
    'French Bulldog', 'Havanese', 'Italian Greyhound', 'Japanese Chin', 'Lancashire Heeler',
    'Lhasa Apso', 'Lowchen', 'Maltese', 'Manchester Terrier', 'Standard Manchester Terrier',
    'Toy Manchester Terrier', 'Miniature Pinscher', 'Miniature Schnauzer', 'Norfolk Terrier',
    'Norwich Terrier', 'Papillon', 'Parson Russell Terrier', 'Pekingese', 'Pomeranian',
    'Poodle', 'Miniature Poodle', 'Toy Poodle', 'Portuguese Podengo (Pequeno)', 'Pug',
    'Rat Terrier', 'Schipperke', 'Scottish Terrier', 'Shiba Inu', 'Shih Tzu', 'Silky Terrier',
    'Smooth Fox Terrier', 'Tibetan Spaniel', 'Toy Fox Terrier', 'Yorkshire Terrier',
    'Xoloitzcuintli',
]
TYPE4_SIZES = (
    ['Large'] * 19 + ['Medium Large'] * 29 + ['Medium'] * 37 + ['Small Medium'] * 32 +
    ['Small'] * 53
)
DANGEROUS_BREEDS = [
    'Dalmatian', 'Great Dane', 'Presa Canario', 'Doberman Pinsch', 'Chow Chow',
    'Alaskan Malamute', 'Wolf-Dog Hybrid', 'German Shepherd', 'Rottweiler', 'Pit Bull',
]


def _table(keys: list[str], values: list[Any], column: str) -> pd.DataFrame:
    """Cell 1's lookup frames: Breed11 upper-cased keys, one value column."""
    return pd.DataFrame({"Breed11": [k.upper() for k in keys], column: values})


def _code(df: pd.DataFrame, column: str, new: str, mapping: dict[str, int]) -> None:
    for value, code in mapping.items():
        df.loc[df[column] == value, new] = code


def _age(df: pd.DataFrame) -> None:
    words = [a.split() if isinstance(a, str) else None for a in df["AgeuponOutcome"]]
    df["AgeuponOutcome_num"] = [int(w[0]) if w is not None else 0 for w in words]
    df["AgeuponOutcome_lad"] = [w[1] if w is not None else "day" for w in words]


def _days(df: pd.DataFrame) -> None:
    factor = df["AgeuponOutcome_lad"].map({"years": 365, "months": 30, "weeks": 7}).fillna(1)
    df["AgeuponOutcome_num"] = df["AgeuponOutcome_num"] * factor.astype("int64")


def _age_band(num: pd.Series, test: bool) -> np.ndarray:
    band = np.full(len(num), 2)
    band[(num <= 480).to_numpy()] = 1
    middle = (480 < num) & ((num < 2555) if test else (num <= 2555))
    band[middle.to_numpy()] = 2
    band[(2555 < num).to_numpy()] = 3
    return band


def _breeds(df: pd.DataFrame) -> None:
    parts = df["Breed"].str.split("/")
    df["Breed1"] = parts.str[0]
    df["Breed2"] = [p[1] if len(p) > 1 else "One_Breed" for p in parts]
    df["Breed11"] = df["Breed1"].str.split(" Mix").str[0].str.upper()
    df["Top_Mix"] = df["Breed"].str.contains(" Mix", regex=False).astype("int64")


def _second(words: list[str], fill: str) -> str:
    return words[1] if len(words) > 1 else fill


def _colours(df: pd.DataFrame) -> None:
    colours = df["Color"].str.split("/")
    df["Color1"] = colours.str[0]
    df["Color2"] = [_second(c, "") for c in colours]
    df["Color_prin1"] = df["Color1"].str.split(" ").str[0]
    df["Shade1"] = [_second(c.split(" "), "") for c in df["Color1"]]
    df["Color_prin2"] = df["Color2"].str.split(" ").str[0]
    df["Shade2"] = [_second(c.split(" "), "") for c in df["Color2"]]
    df["Unicolor"] = (df["Color2"] == "").astype("int64")


def _dates(df: pd.DataFrame) -> None:
    when = pd.DatetimeIndex(df["DateTime"])
    for part in ("year", "month", "day", "hour", "minute", "dayofweek", "quarter"):
        df[part] = getattr(when, part)
    df["weekofyear"] = when.isocalendar().week.to_numpy().astype("int64")


def _am_pm(hour: np.ndarray, last_band_hour: np.ndarray) -> np.ndarray:
    band = np.zeros(len(hour), dtype="int64")
    band[(8 <= hour) & (hour <= 11)] = 1
    band[(12 <= hour) & (hour <= 14)] = 2
    band[(14 <= hour) & (hour <= 18)] = 3
    band[18 < last_band_hour] = 4
    return band


def _season(month: np.ndarray) -> np.ndarray:
    season = np.zeros(len(month), dtype="int64")
    season[(4 <= month) & (month <= 6)] = 1
    season[(7 <= month) & (month <= 9)] = 2
    season[(10 <= month) & (month <= 12)] = 3
    return season


def _holidays(month: np.ndarray, day: np.ndarray) -> np.ndarray:
    holiday = np.zeros(len(month), dtype="int64")
    for m, first, last, code in HOLIDAYS:
        holiday[(month == m) & (first <= day) & (day <= last)] = code
    return holiday


def _clean(tr: pd.DataFrame, ts: pd.DataFrame) -> dict[str, list[pd.DataFrame]]:
    """Cell 0's clean(tr, ts): both parts in place, the subtype sums of the training rows."""
    tr.drop("AnimalID", axis=1, inplace=True)
    for subtype in SUBTYPES:
        tr[subtype] = (tr[SUBTYPE] == subtype).astype("int64")
    right = [pd.DataFrame(tr.groupby(["Breed"])[s].sum()) for s in SUBTYPES]
    for df in (tr, ts):
        df["Name_bool"] = pd.isnull(df["Name"]).astype(int)
        _code(df, "AnimalType", "AnimalType_cat", {"Dog": 0, "Cat": 1})
        _code(df, "SexuponOutcome", "SexuponOutcome_cat", {
            "Intact Female": 0, "Spayed Female": 1, "Neutered Male": 2, "Intact Male": 3,
            "Unknown": 4})
        _code(df, "SexuponOutcome", "Type_sex", {
            "Intact Female": 1, "Spayed Female": 1, "Neutered Male": 2, "Intact Male": 2,
            "Unknown": 3})
        _code(df, "SexuponOutcome", "sprayed", {
            "Intact Female": 1, "Spayed Female": 2, "Neutered Male": 2, "Intact Male": 1,
            "Unknown": 3})
        _age(df)
    for df in (tr, ts):
        for word in ("year", "day", "month", "week"):
            df.replace(word, word + "s", inplace=True)
    for df in (tr, ts):
        _days(df)
    tr["AgeuponOutcome_cat"] = _age_band(tr["AgeuponOutcome_num"], test=False)
    ts["AgeuponOutcome_cat"] = _age_band(ts["AgeuponOutcome_num"], test=True)
    for df in (tr, ts):
        _breeds(df)
        _colours(df)
        _dates(df)
    train_hour = tr["hour"].to_numpy()
    if len(ts) > len(tr):
        raise KeyError("cell 0, l. 368 reads tr['hour'][i] for every test row i")
    tr["am_pm"] = _am_pm(train_hour, train_hour)
    ts["am_pm"] = _am_pm(ts["hour"].to_numpy(), train_hour[:len(ts)])
    for df in (tr, ts):
        df["Season"] = _season(df["month"].to_numpy())
        df["Holidays"] = _holidays(df["month"].to_numpy(), df["day"].to_numpy())
    left = [pd.DataFrame(tr.groupby(["AgeuponOutcome_num"])[s].sum()) for s in SUBTYPES]
    by_breed11 = [pd.DataFrame(tr.groupby(["Breed11"])[s].sum()) for s in SUBTYPES]
    tr.drop([SUBTYPE, *SUBTYPES], axis=1, inplace=True)
    return {"Breed": right, "AgeuponOutcome_num": left, "Breed11": by_breed11}


def _merge_all(df: pd.DataFrame, key: str, tables: list[pd.DataFrame]) -> pd.DataFrame:
    for table in tables:
        df = df.merge(table, left_on=key, right_index=True, how="left")
    return df


def _clean_v2(train: pd.DataFrame, sums: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    """Cell 1's clean_v2 on one part."""
    l3 = pd.DataFrame({"Groups": GROUP_BREEDS, "Breed11": [g.upper() for g in GROUP_NAMES]})
    train = pd.merge(train, l3, on="Breed11", how="left")
    for year, ranks in (("2013", RANK_2013), ("2014", RANK_2014), ("2015", RANK_2015)):
        train = pd.merge(train, _table(RANKED_BREEDS, ranks, "Classement_" + year),
                         on="Breed11", how="left")
    for year in ("2013", "2014", "2015"):
        column = "Classement_" + year
        train[column] = train[column].fillna(MISSING).astype(float)
    for column, breeds, values in (
        ("Type2", TYPE2_BREEDS, TYPE2_SIZES), ("App", APP_BREEDS, ["Appartments"] * 10),
        ("Family", FAMILY_BREEDS, ["Family"] * 10), ("Hairless", HAIRLESS_BREEDS, ["Hairless"] * 4),
        ("Hypoa", HYPOA_BREEDS, ["Hypoallergenic"] * 17), ("Kids", KIDS_BREEDS, ["Kids"] * 9),
        ("Smart", SMART_BREEDS, ["Smart"] * 10),
    ):
        train = pd.merge(train, _table(breeds, values, column), on="Breed11", how="left")
        train[column] = train[column].fillna("Autres")
    train = _merge_all(train, "Breed", sums["Breed"])
    train = _merge_all(train, "AgeuponOutcome_num", sums["AgeuponOutcome_num"])
    train = _merge_all(train, "Breed11", sums["Breed11"])
    train.drop([s + "_x" for s in SUBTYPES], axis=1, inplace=True)
    train = pd.merge(train, _table(TYPE4_BREEDS, TYPE4_SIZES, "Type4"), on="Breed11", how="left")
    train = pd.merge(train, _table(DANGEROUS_BREEDS, ["Dangerous Dog"] * 10, "DG"),
                     on="Breed11", how="left")
    train["DG"] = train["DG"].fillna("Autres")
    return train


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 0–2 over every row: the first `first_part` rows are the author's train."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        tr = X.iloc[:cut].reset_index(drop=True)
        ts = X.iloc[cut:].drop(columns=[SUBTYPE, "AnimalID"], errors="ignore").reset_index(drop=True)
        sums = _clean(tr, ts)
        parts = []
        for part, version in ((tr, "Train"), (ts, "Test")):
            part = pd.get_dummies(_clean_v2(part, sums), columns=DUMMIES, dtype=np.uint8)
            part["version"] = version
            parts.append(part)
        result = pd.concat(parts, ignore_index=True, sort=True)
        return result.select_dtypes(include=KEPT_DTYPES).fillna(MISSING)


class AveragedBoosters(ClassifierMixin, BaseEstimator):
    """Cell 7: the mean probability of five xgb.train boosters."""

    def __init__(self, num_round: int = 125, random_state: int = 0) -> None:
        self.num_round = num_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AveragedBoosters":
        self.classes_ = np.arange(5)
        dtrain = xgb.DMatrix(X, np.asarray(y), missing=MISSING, nthread=N_JOBS)
        self.boosters_ = [
            xgb.train({**params, "seed": self.random_state, "nthread": N_JOBS}, dtrain,
                      self.num_round)
            for params in BOOSTERS
        ]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        dtest = xgb.DMatrix(X, missing=MISSING, nthread=N_JOBS)
        b1, b2, b3, b4, b5 = (b.predict(dtest) for b in self.boosters_)
        return (b1 + b2 + b3 + b4 + b5) / 5

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    raw = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "train.csv.gz"
    subtypes = pd.read_csv(raw, usecols=["AnimalID", SUBTYPE], dtype=str)
    frame = frame.merge(subtypes, on="AnimalID", how="left", validate="one_to_one")
    frame = frame[[*frame.columns[:4], SUBTYPE, *frame.columns[4:-1]]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AveragedBoosters())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    rows = pd.concat([train.drop(columns=[TARGET]), held.drop(columns=[TARGET, SUBTYPE])])
    features = prepare.fit_transform(rows)
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].map(CODES).to_numpy())
    probabilities = model.predict_proba(held_rows)
    metric = log_loss(held[TARGET].map(CODES).to_numpy(), probabilities, labels=list(range(5)))
    return RunResult(
        float(metric), held.index.to_numpy(), CLASSES[probabilities.argmax(axis=1)]
    )
