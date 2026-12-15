"""Every country's name, demonyms and capital, and region words, for neutering (item 8).

The 80 study countries have fuller name tables in crisisbench.names (cities, people,
central banks, currencies over time). This list covers the rest of the world, so a
neutered dossier also hides neighbours and trading partners, which identify a country
almost as well as its own name ("bordered by Tanzania to the south, Uganda to the west").

One line per country: names (first is the usual one), then demonyms, then capitals,
groups separated by "|", alternatives by ";". Former states are included because
Wikipedia history sections name them.
"""

from __future__ import annotations

_COUNTRIES = """
Afghanistan|Afghan;Afghans|Kabul
Albania|Albanian;Albanians|Tirana
Algeria|Algerian;Algerians|Algiers
Andorra|Andorran|Andorra la Vella
Angola|Angolan;Angolans|Luanda
Antigua and Barbuda|Antiguan|St. John's
Argentina;Argentine Republic|Argentine;Argentinian;Argentines;Argentinians|Buenos Aires
Armenia|Armenian;Armenians|Yerevan
Australia|Australian;Australians|Canberra
Austria|Austrian;Austrians|Vienna
Azerbaijan|Azerbaijani;Azeri;Azerbaijanis|Baku
Bahamas;The Bahamas|Bahamian|Nassau
Bahrain|Bahraini|Manama
Bangladesh|Bangladeshi;Bangladeshis|Dhaka;Dacca
Barbados|Barbadian;Bajan|Bridgetown
Belarus;Byelorussia|Belarusian;Belarusians|Minsk
Belgium|Belgian;Belgians|Brussels
Belize|Belizean|Belmopan
Benin;Dahomey|Beninese|Porto-Novo;Cotonou
Bhutan|Bhutanese|Thimphu
Bolivia|Bolivian;Bolivians|La Paz;Sucre
Bosnia and Herzegovina;Bosnia|Bosnian;Bosnians;Herzegovinian|Sarajevo
Botswana;Bechuanaland|Motswana;Batswana|Gaborone
Brazil|Brazilian;Brazilians|Brasília;Brasilia
Brunei|Bruneian|Bandar Seri Begawan
Bulgaria|Bulgarian;Bulgarians|Sofia
Burkina Faso;Upper Volta|Burkinabé;Burkinabe|Ouagadougou
Burundi|Burundian;Burundians|Gitega;Bujumbura
Cambodia;Kampuchea|Cambodian;Cambodians;Khmer|Phnom Penh
Cameroon|Cameroonian;Cameroonians|Yaoundé;Yaounde;Douala
Canada|Canadian;Canadians|Ottawa
Cape Verde;Cabo Verde|Cape Verdean|Praia
Central African Republic|Central African|Bangui
Chad|Chadian;Chadians|N'Djamena
Chile|Chilean;Chileans|Santiago
China;People's Republic of China;PRC|Chinese|Beijing;Peking
Colombia|Colombian;Colombians|Bogotá;Bogota
Comoros|Comorian|Moroni
Democratic Republic of the Congo;DR Congo;DRC;Congo-Kinshasa;Zaire|Congolese|Kinshasa
Republic of the Congo;Congo-Brazzaville;Congo|Congolese|Brazzaville
Costa Rica|Costa Rican;Costa Ricans|San José
Croatia|Croatian;Croat;Croatians;Croats|Zagreb
Cuba|Cuban;Cubans|Havana
Cyprus|Cypriot;Cypriots|Nicosia
Czech Republic;Czechia|Czech;Czechs|Prague
Czechoslovakia|Czechoslovak|
Denmark|Danish;Dane;Danes|Copenhagen
Djibouti|Djiboutian|
Dominica|Dominican|Roseau
Dominican Republic|Dominican;Dominicans|Santo Domingo
East Timor;Timor-Leste|Timorese|Dili
Ecuador|Ecuadorian;Ecuadorean;Ecuadorians|Quito;Guayaquil
Egypt|Egyptian;Egyptians|Cairo
El Salvador|Salvadoran;Salvadorian;Salvadorans|San Salvador
Equatorial Guinea|Equatoguinean|Malabo
Eritrea|Eritrean;Eritreans|Asmara
Estonia|Estonian;Estonians|Tallinn
Eswatini;Swaziland|Swazi;Swazis|Mbabane
Ethiopia;Abyssinia|Ethiopian;Ethiopians|Addis Ababa
Fiji|Fijian;Fijians|Suva
Finland|Finnish;Finn;Finns|Helsinki
France;French Republic|French;Frenchman|Paris
Gabon|Gabonese|Libreville
Gambia;The Gambia|Gambian;Gambians|Banjul
Georgia|Georgian;Georgians|Tbilisi
Germany;West Germany;East Germany|German;Germans|Berlin;Bonn
Ghana;Gold Coast|Ghanaian;Ghanaians|Accra
Greece;Hellenic Republic|Greek;Greeks;Hellenic|Athens
Grenada|Grenadian|St. George's
Guatemala|Guatemalan;Guatemalans|Guatemala City
Guinea|Guinean;Guineans|Conakry
Guinea-Bissau|Bissau-Guinean|Bissau
Guyana|Guyanese|Georgetown
Haiti|Haitian;Haitians|Port-au-Prince
Honduras|Honduran;Hondurans|Tegucigalpa
Hong Kong|Hongkonger;Hong Konger|
Hungary|Hungarian;Hungarians;Magyar|Budapest
Iceland|Icelandic;Icelander;Icelanders|Reykjavík;Reykjavik
India|Indian;Indians|New Delhi;Delhi
Indonesia|Indonesian;Indonesians|Jakarta
Iran;Persia|Iranian;Iranians;Persian|Tehran
Iraq|Iraqi;Iraqis|Baghdad
Ireland;Republic of Ireland|Irish|Dublin
Israel|Israeli;Israelis|Jerusalem;Tel Aviv
Italy|Italian;Italians|Rome
Ivory Coast;Côte d'Ivoire;Cote d'Ivoire|Ivorian;Ivorians|Yamoussoukro;Abidjan
Jamaica|Jamaican;Jamaicans|Kingston
Japan|Japanese|Tokyo
Jordan|Jordanian;Jordanians|Amman
Kazakhstan|Kazakh;Kazakhstani;Kazakhs|Astana;Nur-Sultan;Almaty;Alma-Ata
Kenya|Kenyan;Kenyans|Nairobi
Kiribati|I-Kiribati|Tarawa
Kosovo|Kosovar;Kosovan;Kosovars|Pristina
Kuwait|Kuwaiti;Kuwaitis|Kuwait City
Kyrgyzstan;Kirghizia|Kyrgyz;Kyrgyzstani|Bishkek
Laos|Lao;Laotian;Laotians|Vientiane
Latvia|Latvian;Latvians|Riga
Lebanon|Lebanese|Beirut
Lesotho;Basutoland|Basotho;Mosotho|Maseru
Liberia|Liberian;Liberians|Monrovia
Libya|Libyan;Libyans|Tripoli
Liechtenstein|Liechtensteiner|Vaduz
Lithuania|Lithuanian;Lithuanians|Vilnius
Luxembourg|Luxembourgish;Luxembourger|
Macau;Macao|Macanese|
Madagascar|Malagasy|Antananarivo
Malawi;Nyasaland|Malawian;Malawians|Lilongwe
Malaysia;Malaya|Malaysian;Malaysians;Malay|Kuala Lumpur;Putrajaya
Maldives|Maldivian|Malé
Mali|Malian;Malians|Bamako
Malta|Maltese|Valletta
Marshall Islands|Marshallese|Majuro
Mauritania|Mauritanian;Mauritanians|Nouakchott
Mauritius|Mauritian;Mauritians|Port Louis
Mexico|Mexican;Mexicans|Mexico City
Micronesia|Micronesian|Palikir
Moldova;Moldavia|Moldovan;Moldovans|Chișinău;Chisinau
Monaco|Monégasque;Monegasque|
Mongolia|Mongolian;Mongolians|Ulaanbaatar;Ulan Bator
Montenegro|Montenegrin;Montenegrins|Podgorica
Morocco|Moroccan;Moroccans|Rabat;Casablanca
Mozambique|Mozambican;Mozambicans|Maputo
Myanmar;Burma|Burmese;Myanma|Naypyidaw;Yangon;Rangoon
Namibia;South West Africa|Namibian;Namibians|Windhoek
Nauru|Nauruan|
Nepal|Nepali;Nepalese|Kathmandu
Netherlands;Holland|Dutch|Amsterdam;The Hague
New Zealand|New Zealander;New Zealanders;Kiwi|Wellington
Nicaragua|Nicaraguan;Nicaraguans|Managua
Niger|Nigerien;Nigeriens|Niamey
Nigeria|Nigerian;Nigerians|Abuja;Lagos
North Korea;Democratic People's Republic of Korea;DPRK|North Korean;North Koreans|Pyongyang
North Macedonia;Macedonia|Macedonian;Macedonians|Skopje
Norway|Norwegian;Norwegians|Oslo
Oman|Omani;Omanis|Muscat
Pakistan|Pakistani;Pakistanis|Islamabad;Karachi
Palau|Palauan|Ngerulmud
Palestine;West Bank;Gaza Strip;Gaza|Palestinian;Palestinians|Ramallah
Panama|Panamanian;Panamanians|Panama City
Papua New Guinea|Papua New Guinean|Port Moresby
Paraguay|Paraguayan;Paraguayans|Asunción;Asuncion
Peru|Peruvian;Peruvians|Lima
Philippines|Filipino;Filipinos;Philippine|Manila
Poland|Polish;Pole;Poles|Warsaw
Portugal|Portuguese|Lisbon
Qatar|Qatari;Qataris|Doha
Romania|Romanian;Romanians|Bucharest
Russia;Russian Federation;Soviet Union;USSR;U.S.S.R.|Russian;Russians;Soviet;Soviets|Moscow
Rwanda|Rwandan;Rwandans|Kigali
Saint Kitts and Nevis|Kittitian|Basseterre
Saint Lucia|Saint Lucian|Castries
Saint Vincent and the Grenadines|Vincentian|Kingstown
Samoa|Samoan;Samoans|Apia
San Marino|Sammarinese|
São Tomé and Príncipe;Sao Tome and Principe|Santomean|
Saudi Arabia|Saudi;Saudis;Saudi Arabian|Riyadh
Senegal|Senegalese|Dakar
Serbia;Serbia and Montenegro;Yugoslavia|Serbian;Serb;Serbs;Yugoslav;Yugoslavs|Belgrade
Seychelles|Seychellois|Victoria
Sierra Leone|Sierra Leonean;Sierra Leoneans|Freetown
Singapore|Singaporean;Singaporeans|
Slovakia|Slovak;Slovaks;Slovakian|Bratislava
Slovenia|Slovene;Slovenian;Slovenes;Slovenians|Ljubljana
Solomon Islands|Solomon Islander|Honiara
Somalia;Somaliland|Somali;Somalis|Mogadishu;Hargeisa
South Africa|South African;South Africans|Pretoria;Cape Town;Johannesburg
South Korea;Republic of Korea;Korea|South Korean;South Koreans;Korean;Koreans|Seoul
South Sudan|South Sudanese|Juba
Spain|Spanish;Spaniard;Spaniards|Madrid
Sri Lanka;Ceylon|Sri Lankan;Sri Lankans;Sinhalese;Tamil|Colombo;Sri Jayawardenepura Kotte
Sudan|Sudanese|Khartoum
Suriname;Surinam|Surinamese|Paramaribo
Sweden|Swedish;Swede;Swedes|Stockholm
Switzerland|Swiss|Bern;Berne;Zurich;Geneva
Syria|Syrian;Syrians|Damascus
Taiwan;Republic of China|Taiwanese|Taipei
Tajikistan|Tajik;Tajiks;Tajikistani|Dushanbe
Tanzania;Tanganyika;Zanzibar|Tanzanian;Tanzanians|Dodoma;Dar es Salaam
Thailand;Siam|Thai;Thais|Bangkok
Togo|Togolese|Lomé;Lome
Tonga|Tongan;Tongans|Nukuʻalofa
Trinidad and Tobago;Trinidad|Trinidadian;Tobagonian|Port of Spain
Tunisia|Tunisian;Tunisians|Tunis
Turkey;Türkiye|Turkish;Turk;Turks|Ankara;Istanbul
Turkmenistan|Turkmen|Ashgabat
Tuvalu|Tuvaluan|Funafuti
Uganda|Ugandan;Ugandans|Kampala
Ukraine|Ukrainian;Ukrainians|Kyiv;Kiev
United Arab Emirates;UAE;Emirates|Emirati;Emiratis|Abu Dhabi;Dubai
United Kingdom;Great Britain;Britain;UK;U.K.;England;Scotland;Wales;Northern Ireland|British;Briton;Britons;English;Scottish;Scots;Welsh|London;Edinburgh
United States;United States of America;USA;U.S.A.;America|American;Americans|Washington;Washington, D.C.;New York
Uruguay|Uruguayan;Uruguayans|Montevideo
Uzbekistan|Uzbek;Uzbeks;Uzbekistani|Tashkent
Vanuatu|Ni-Vanuatu|Port Vila
Vatican City;Holy See|Vatican|
Venezuela|Venezuelan;Venezuelans|Caracas
Vietnam;Viet Nam|Vietnamese|Hanoi;Ho Chi Minh City;Saigon
Yemen|Yemeni;Yemenis|Sanaa;Sana'a;Aden
Zambia;Northern Rhodesia|Zambian;Zambians|Lusaka
Zimbabwe;Rhodesia;Southern Rhodesia|Zimbabwean;Zimbabweans;Rhodesian|Harare;Salisbury
"""

# Regions, continents, blocs and seas that place a country. Masked as "[region]".
REGIONS = """
Africa;African;Africans;Sub-Saharan Africa;sub-Saharan Africa;sub-Saharan;Sub-Saharan;North Africa;West Africa;East Africa;
Southern Africa;Central Africa;Horn of Africa;Sahel;Sahara;Maghreb;Great Lakes region;
Asia;Asian;Asians;East Asia;Southeast Asia;South-East Asia;South Asia;Central Asia;Indian subcontinent;Indochina;
Middle East;Middle Eastern;Near East;Gulf;Persian Gulf;Arabian Peninsula;Arab;Arabs;Arab world;Levant;Caucasus;
Europe;European;Europeans;Eastern Europe;Western Europe;Central Europe;Southern Europe;Northern Europe;Balkans;Balkan;
Scandinavia;Scandinavian;Nordic;Baltic;Baltics;Iberian Peninsula;Mediterranean;
Latin America;Latin American;South America;South American;Central America;Central American;North America;
North American;Caribbean;Andes;Andean;Amazon;Patagonia;Southern Cone;
Oceania;Pacific;Pacific Islands;Australasia;
Atlantic Ocean;Atlantic;Pacific Ocean;Indian Ocean;Red Sea;Black Sea;Caspian Sea;Baltic Sea;North Sea;Arabian Sea;
South China Sea;Gulf of Guinea;Gulf of Aden;Bay of Bengal;Lake Victoria;Lake Tanganyika;Nile;
European Union;EU;eurozone;euro area;Euro area;Eurozone;ASEAN;Mercosur;MERCOSUR;ECOWAS;SADC;
East African Community;COMESA;CFA franc;WAEMU;CEMAC;GCC;Gulf Cooperation Council;OPEC;Commonwealth of Independent States;
CIS;NAFTA;USMCA;Pacific Alliance;CARICOM;African Union;Arab League;
"""


def _split(s: str) -> list[str]:
    return [x.strip() for x in s.split(";") if x.strip()]


COUNTRIES: list[tuple[list[str], list[str], list[str]]] = []
for _line in _COUNTRIES.strip().splitlines():
    _n, _d, _c = (_line.split("|") + ["", ""])[:3]
    COUNTRIES.append((_split(_n), _split(_d), _split(_c)))

REGION_TERMS = _split(REGIONS.replace("\n", ""))
