# Knowledge Structure and Temporal Trends of Contactless Wireless Sensing Research for Health Monitoring in Older Adults: Systematic Search of Abstracts

Giran Lee, Yu Ge, Hyowon Kim

**Background:** Contactless wireless sensing, such as radar, Wi-Fi, and radio frequency identification (RFID), can monitor vital signs, falls, and daily activities of older adults without skin-contact sensors or cameras. However, few studies have examined research trends across these technologies.

**Objective:** This study aimed to identify the knowledge structure and temporal trends of contactless wireless sensing research for health monitoring of older adults.

**Methods:** We analyzed abstracts of 328 journal articles from five databases (through October 30, 2026) using text network analysis, BERTopic topic modeling, and simple linear regression of annual topic proportions.

**Results:** Overall, 235 (71.6%) articles were published in 2020 or later, and the predominant technology shifted from RFID (59% in 2006–2014) to radar (64.7% in 2020 or later). The keyword network comprised four clusters: home-based activity and location monitoring; sleep, vital sign, and behavior monitoring; radar-based fall and gait detection with deep learning; and Wi-Fi channel state information sensing. Seven topics were identified in three domains: location and activity monitoring (32.3%), fall detection (30.2%), and physiological and functional assessment (26.8%). Deep learning–based radar fall detection increased significantly, whereas RFID-based indoor location and care management decreased significantly. Among the 35 unassigned articles, eight examined bed-related movements and two examined behavioral symptoms of dementia.

**Conclusions:** Research on deep learning–based radar fall detection has increased, whereas bed-related movements and behavioral symptoms of dementia did not form distinct topics. Applying contactless wireless sensing to the care of older adults requires interdisciplinary research that validates these technologies in real-world and care settings.

## Files

- `included_studies.xlsx`: 328 included studies (DOI, PMID). Abstracts are not included because of database copyright.
- `synonyms.xlsx`, `special_words.xlsx`, `stopwords.xlsx`: dictionaries
- `word_statistics_2.xlsx`, `CoWord_62_w14.xlsx`, `Jaccard_62.xlsx`, `louvain.xlsx`: NetMiner results
- `bertopic_2_doc_topics.xlsx`: BERTopic topic assignment
- `01_preprocessing.py`, `02_topic_modeling.py`, `03_topic_trends.py`: analysis code
