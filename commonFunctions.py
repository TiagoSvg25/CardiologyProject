'''
In this file will be functions that can be used in every part of the project and in any section 
'''


def get_categorical_variables():
    categorical_variables = [
        'Convenio', 'PULSOS', 'PPA', 'NORMAL X ANORMAL',
        'B2', 'SOPRO', 'HDA 1', 'HDA2', 'SEXO', 'MOTIVO1',
        'MOTIVO2'
    ]

    return categorical_variables

def get_numeric_variables():
    numeric_variables = [
        'Peso', 'Altura', 'IMC', 'IDADE',
        'PA SISTOLICA', 'PA DIASTOLICA', 'FC'
    ]

    return numeric_variables

def get_datetime_variables():
    datetime_variables = [
        'Atendimento', 'DN'
    ]

    return datetime_variables