<?php
/**
 * Plugin Name: Doremon AI Chat Widget
 * Description: Automatically injects the Doremon website chatbot widget into every page.
 * Version: 1.0.0
 * Author: Doremon AI
 */

if (!defined('ABSPATH')) {
    exit;
}

add_action('admin_menu', function () {
    add_options_page(
        'Doremon AI Chat',
        'Doremon AI Chat',
        'manage_options',
        'doremon-chat',
        'doremon_chat_settings_page'
    );
});

add_action('admin_init', function () {
    register_setting('doremon_chat_opts', 'doremon_server_url', [
        'sanitize_callback' => function ($v) {
            $u = esc_url_raw(trim($v));
            return rtrim($u, '/');
        },
    ]);
    register_setting('doremon_chat_opts', 'doremon_widget_key', [
        'sanitize_callback' => function ($v) {
            return preg_replace('/[^a-zA-Z0-9_\-]/', '', trim($v));
        },
    ]);
});

function doremon_chat_settings_page() {
    ?>
    <div class="wrap">
        <h1>Doremon AI Chat Widget</h1>
        <form method="post" action="options.php">
            <?php settings_fields('doremon_chat_opts'); ?>
            <table class="form-table">
                <tr>
                    <th scope="row"><label for="doremon_server_url">Doremon Server URL</label></th>
                    <td>
                        <input name="doremon_server_url" id="doremon_server_url" type="url" class="regular-text"
                               value="<?php echo esc_attr(get_option('doremon_server_url', '')); ?>"
                               placeholder="https://bot.yourdomain.com" />
                    </td>
                </tr>
                <tr>
                    <th scope="row"><label for="doremon_widget_key">Widget Key (pk_live_...)</label></th>
                    <td>
                        <input name="doremon_widget_key" id="doremon_widget_key" type="text" class="regular-text"
                               value="<?php echo esc_attr(get_option('doremon_widget_key', '')); ?>"
                               placeholder="pk_live_..." />
                    </td>
                </tr>
            </table>
            <?php submit_button('Save & Enable Widget'); ?>
        </form>
    </div>
    <?php
}

add_action('wp_footer', function () {
    $server = rtrim(get_option('doremon_server_url', ''), '/');
    $key = get_option('doremon_widget_key', '');
    if (empty($server) || empty($key)) {
        return;
    }
    $src = esc_url($server . '/static/widget.js');
    $safe_key = esc_attr($key);
    echo "\n<script src=\"{$src}\" data-key=\"{$safe_key}\" defer></script>\n";
});
