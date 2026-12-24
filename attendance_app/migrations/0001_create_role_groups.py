from django.db import migrations


ROLE_GROUPS = ("Student", "Teacher")


def create_role_groups(apps, schema_editor):
    """Create the two role groups when the app is migrated."""
    group_model = apps.get_model("auth", "Group")
    database = schema_editor.connection.alias
    for role_name in ROLE_GROUPS:
        group_model.objects.using(database).get_or_create(name=role_name)


class Migration(migrations.Migration):
    initial = True

    dependencies = [
        ("auth", "0012_alter_user_first_name_max_length"),
    ]

    operations = [
        migrations.RunPython(create_role_groups, migrations.RunPython.noop),
    ]
